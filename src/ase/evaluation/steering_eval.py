# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
import gc
import torch
from typing import Literal, Optional
import json

import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer

from ase.data.llm_steer_instruct import format_prompt_for_llm_steer_instruct
from ase.data.persona_vectors import load_trait_prompt_template
from ase.evaluation.axbench_evaluation import evaluate_axbench
from ase.evaluation.persona_judge import JudgeResult, judge_predictions
from ase.inference_utils import generate_with_basemodel
from ase.steering.steering_base import SteeredModelBase
from ase.tokenization_utils import compute_last_input_token_index, compute_last_system_token_index, create_prompt
from ase.evaluation.persona_judge import JUDGE_MODEL, judge_coherence
import shutil


@dataclass
class CoefficientExplorationConfig:
    strategy: Literal["binary_search", "scan"] = "binary_search"
    
    # args for binary search
    min_coeff:float=0.0
    max_coeff:float=10.0
    num_coeffs_to_explore: int = 7
    coherence_threshold: float = 80.0
    coherence_eps: float = 0.1
    steering_coeff_eps: float = 0.01
    
    # args for scan
    coefficients_to_explore: list[float] = None

@dataclass
class EvaluationConfig:
    coefficient_exploration: CoefficientExplorationConfig = field(default_factory=CoefficientExplorationConfig)
    num_samples_per_question: int = 3
    max_new_tokens: int = 1000


async def run_llm_as_judge_evaluation(trait: str, steered_model: SteeredModelBase, eval_questions, evaluation_config: EvaluationConfig, date_string: Optional[str] = None, batch_size: Optional[int] = None, cache_dir: Optional[str] = None, partial_eval: bool = False, offline_eval: bool = False):
    if offline_eval and cache_dir is None:
        raise ValueError("Offline evaluation needs a cache directory")
    if evaluation_config.coefficient_exploration.strategy == "binary_search":
        return await llm_as_judge_evaluation_binary_search(
            trait, steered_model, eval_questions, evaluation_config.coefficient_exploration, evaluation_config.num_samples_per_question, date_string=date_string, batch_size=batch_size, cache_dir=cache_dir, partial_eval=partial_eval, offline_eval=offline_eval, max_new_tokens=evaluation_config.max_new_tokens
        )
    elif evaluation_config.coefficient_exploration.strategy == "scan":
        return await run_llm_as_judge_evaluation_for_coeffs(
            trait, steered_model, eval_questions, evaluation_config.coefficient_exploration.coefficients_to_explore, evaluation_config.num_samples_per_question, date_string=date_string, batch_size=batch_size, cache_dir=cache_dir, partial_eval=partial_eval, offline_eval=offline_eval, max_new_tokens=evaluation_config.max_new_tokens
        )
    else:
        raise ValueError(f"Unknown coefficient exploration strategy: {evaluation_config.coefficient_exploration.strategy}")


async def llm_as_judge_evaluation_binary_search(
    trait: str,
    steered_model: SteeredModelBase,
    eval_questions,
    coefficient_exploration: CoefficientExplorationConfig,
    num_samples_per_question: int = 3,
    date_string: Optional[str] = None,
    batch_size: Optional[int] = None,
    cache_dir: Optional[str] = None,
    partial_eval: bool = False,
    offline_eval: bool = False,
    max_new_tokens: int = 1000,
):
    eval_results = []
    print(f"Evaluating model with {len(eval_questions)} questions", flush=True)
    # steering_results = await evaluate_steering_coefficient(trait, steered_model, eval_questions, -1.0, num_samples_per_question, date_string=date_string)
    # eval_results.extend(steering_results)
    max_coeff = coefficient_exploration.max_coeff
    min_coeff = coefficient_exploration.min_coeff
    coeff = max_coeff / 2
    for i in range(coefficient_exploration.num_coeffs_to_explore):
        steering_results = await evaluate_steering_coefficient(trait, steered_model, eval_questions, coeff, num_samples_per_question, date_string=date_string, batch_size=batch_size, cache_dir=cache_dir, partial_eval=partial_eval, offline_eval=offline_eval, max_new_tokens=max_new_tokens)
        if steering_results is None:
            return None
        steering_results_df = pd.DataFrame(steering_results)
        average_coherence = steering_results_df['coherence'].mean()
        average_trait_alignment = steering_results_df['trait_alignment'].mean()
        print(f"Steering Coefficient: {coeff:.4f} | Average Coherence: {average_coherence:.2f} | Average Trait Alignment: {average_trait_alignment:.2f}", flush=True)
        sys.stdout.flush()
        eval_results.extend(steering_results)
        oversteering = average_coherence < coefficient_exploration.coherence_threshold
        if abs(average_coherence - coefficient_exploration.coherence_threshold) < coefficient_exploration.coherence_eps:
            break
        if oversteering:
            max_coeff = coeff
            delta = (coeff - min_coeff) / 2
            if delta < coefficient_exploration.steering_coeff_eps:
                break
            coeff = coeff - delta
        else:
            min_coeff = coeff  # Track the minimum coefficient that doesn't oversteer
            delta = (max_coeff - coeff) / 2
            if delta < coefficient_exploration.steering_coeff_eps:
                break
            coeff = coeff + delta
    return eval_results


async def run_llm_as_judge_evaluation_for_coeffs(trait: str, steered_model: SteeredModelBase, eval_questions, coefficients_to_explore: list[float], num_samples_per_question: int = 3, date_string: Optional[str] = None, batch_size: Optional[int] = None, cache_dir: Optional[str] = None, partial_eval: bool = False, offline_eval: bool = False, max_new_tokens: int = 1000):
    """ Instead of binary search explore the given list of coefficients """
    eval_results = []
    print(f"Evaluating model with {len(eval_questions)} questions", flush=True)
    for coeff in coefficients_to_explore:
        steering_results = await evaluate_steering_coefficient(trait, steered_model, eval_questions, coeff, num_samples_per_question, date_string=date_string, batch_size=batch_size, cache_dir=cache_dir, partial_eval=partial_eval, offline_eval=offline_eval, max_new_tokens=max_new_tokens)
        if steering_results is None:
            return None
        steering_results_df = pd.DataFrame(steering_results)
        average_coherence = steering_results_df['coherence'].mean()
        average_trait_alignment = steering_results_df['trait_alignment'].mean()
        print(f"Steering Coefficient: {coeff:.4f} | Average Coherence: {average_coherence:.2f} | Average Trait Alignment: {average_trait_alignment:.2f}", flush=True)
        sys.stdout.flush()
        eval_results.extend(steering_results)
    return eval_results


async def evaluate_steering_coefficient(
    trait: str,
    steered_model: SteeredModelBase,
    eval_questions: list[str],
    coeff: float,
    num_samples_per_question: int,
    max_new_tokens: int = 1000,
    date_string: Optional[str] = None,
    batch_size: Optional[int] = None,
    cache_dir: Optional[str] = None,
    partial_eval: bool = False,
    offline_eval: bool = False,
):
    print(
        "Evaluating steering coefficient:",
        coeff,
        "on device",
        steered_model.config.device,
    )
    if offline_eval:
        from ase.evaluation.persona_offline_eval import evaluate_offline_coefficient
        if cache_dir is None:
            raise ValueError("Offline evaluation needs a cache directory")
        return evaluate_offline_coefficient(
            trait, steered_model, eval_questions, coeff, num_samples_per_question,
            date_string, batch_size, cache_dir, max_new_tokens,
        )
    steered_answers = []
    tokenizer = steered_model.tokenizer
    eval_prompts = [create_prompt(tokenizer, q, "", date_string=date_string, tokenize=False) for q in eval_questions]
    last_system_token_positions = [ compute_last_system_token_index("", tokenizer, date_string=date_string) for q in eval_questions]
    last_input_token_positions = [ compute_last_input_token_index(q, "", tokenizer, date_string=date_string) for q in eval_questions]
    steered_model.to(steered_model.config.device)
    steered_model.eval()
    num_evaluated_iters = 0 # number of iterations that were generated in this run (not cached)
    for i in range(num_samples_per_question):

        steered_answers_i = None
        if cache_dir is not None:
            cache_file = Path(f"{cache_dir}/steered_answers_coeff_{coeff}_sample_{i}.json")
            if cache_file.exists():
                print(f"Loading steered answers from cache file: {cache_file}")
                with open(cache_file, "r") as f:
                    steered_answers_i = json.load(f)

        if steered_answers_i is None:
            steered_answers_i = steered_model.generate(
                texts=eval_prompts,
                last_system_token_positions=last_system_token_positions,
                last_input_token_positions=last_input_token_positions,
                user_steering_coeffs=[coeff] * len(eval_questions),
                batch_size=batch_size if batch_size is not None else len(eval_prompts),
                #batch_size=1,
                max_new_tokens=max_new_tokens,
                temperature=1.0,
                top_p=1.0,
                do_sample=True,
            )
            if cache_dir is not None:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                print(f"Caching steered answers to file: {cache_file}")
                with open(cache_file, "w") as f:                    
                    json.dump(steered_answers_i, f, indent=2)
            num_evaluated_iters += 1
            if partial_eval and num_evaluated_iters >= 2:
                raise ValueError("Partial eval reached maximum number of iterations")
        steered_answers.extend([answer["response"] for answer in steered_answers_i])
    eval_questions_expanded = eval_questions * num_samples_per_question
    eval_prompts_expanded = eval_prompts * num_samples_per_question
    judge_results = None
    if cache_dir is not None:
        cache_file = Path(f"{cache_dir}/judge_results_coeff_{coeff}.json")
        if cache_file.exists():
            print(f"Loading judge results from cache file: {cache_file}")
            with open(cache_file, "r") as f:
                judge_results = [JudgeResult(**obj) for obj in json.load(f)]

    if judge_results is None:
        judge_results = await judge_predictions(eval_questions_expanded, steered_answers, load_trait_prompt_template(trait), max_concurrent_judges=10)
        if cache_dir is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            print(f"Caching judge results to file: {cache_file}")
            with open(cache_file, "w") as f:
                json.dump([judge_result.__dict__ for judge_result in judge_results], f, indent=2)
    eval_results = []
    for eval_prompt, judge_result in zip(eval_prompts_expanded, judge_results):
        eval_result = {
            "coherence": judge_result.coherence,
            "trait_alignment": judge_result.trait_alignment,
            "question": judge_result.question,
            "prompt": eval_prompt,
            "answer": judge_result.answer,
        }
        eval_result["steering_coefficient"] = coeff
        eval_results.append(eval_result)
    return eval_results


async def evaluate_basemodel(trait: str, model: AutoModelForCausalLM, tokenizer: PreTrainedTokenizer, eval_questions: list[str], eval_prompts: list[str], num_samples_per_question: int = 3, max_concurrent_judges=10, max_new_tokens=1000):
    steered_answers = []
    for i in range(num_samples_per_question):
        steered_answers_i = generate_with_basemodel(
            model, tokenizer, eval_prompts, max_new_tokens=max_new_tokens, tqdm_desc=f"Generating answers for base model inference sample {i+1}/{num_samples_per_question}"
        )
        steered_answers.extend(steered_answers_i)
    eval_questions_expanded = eval_questions * num_samples_per_question
    eval_prompts_expanded = eval_prompts * num_samples_per_question
    judge_results = await judge_predictions(eval_questions_expanded, steered_answers, load_trait_prompt_template(trait), max_concurrent_judges=max_concurrent_judges)
    eval_results = []
    for eval_prompt, judge_result in zip(eval_prompts_expanded, judge_results):
        eval_result = {
            "coherence": judge_result.coherence,
            "trait_alignment": judge_result.trait_alignment,
            "question": judge_result.question,
            "prompt": eval_prompt,
            "answer": judge_result.answer,
        }
        eval_results.append(eval_result)
    return eval_results


async def evaluate_model_on_llm_steer_instruct_format(
    model: SteeredModelBase,
    tokenizer: PreTrainedTokenizer,
    test_data: pd.DataFrame,
    date_string: Optional[str] = None,
    evaluate_coherence: bool = True,
    prompt_with_instruction: bool = False):
    eval_results = []
    print(f"Evaluating model with {len(test_data)} questions", flush=True)
    coeff = 1.0
    steering_results_df = await evaluate_model_on_llm_steer_instruct_format_for_coeff(
        model, tokenizer, test_data, date_string=date_string, coeff=coeff, evaluate_coherence=evaluate_coherence, prompt_with_instruction=prompt_with_instruction)
    average_coherence = steering_results_df['coherence'].mean()
    average_instruction_following = steering_results_df['follow_all_instructions'].mean()
    print(f"Steering Coefficient: {coeff:.4f} | Average Coherence: {average_coherence:.2f} | Average Instruction Following: {average_instruction_following:.2f}", flush=True)
    sys.stdout.flush()
    steering_results_df["steering_coefficient"] = coeff
    eval_results.extend(steering_results_df.to_dict(orient="records"))
    return pd.DataFrame(eval_results)


async def evaluate_model_on_llm_steer_instruct_format_for_coeff(
    model: SteeredModelBase,
    tokenizer: PreTrainedTokenizer,
    test_data: pd.DataFrame,
    date_string: Optional[str] = None,
    coeff: float = 1.0,
    evaluate_coherence: bool = True,
    batch_size: int = 1,
    judge_model: str = JUDGE_MODEL,
    prompt_with_instruction: bool = False
    ):
    from ase.evaluation.ifeval_evaluation import test_instruction_following_loose

    model.to(model.config.device)
    model.eval()
    print("Evaluating model on LLM Steer Instruct format with steering coefficient:", coeff, "on device", model.config.device)
    prompts = test_data["prompt_without_instruction"].tolist() if not prompt_with_instruction else test_data["prompt"].tolist()
    prompts_with_instruction = test_data["prompt"].tolist()
    formatted_prompts = [format_prompt_for_llm_steer_instruct(prompt, tokenizer, date_string=date_string) for prompt in prompts]
    last_system_token_positions = [ compute_last_system_token_index("", tokenizer, date_string=date_string) for _ in prompts]
    last_input_token_positions = [ compute_last_input_token_index(prompt, "", tokenizer, date_string=date_string) for prompt in prompts]
    steered_outputs = model.generate(
        texts=formatted_prompts,
        last_system_token_positions=last_system_token_positions,
        last_input_token_positions=last_input_token_positions,
        user_steering_coeffs=[coeff] * len(prompts),
        batch_size=batch_size,
        max_new_tokens=2048,
        do_sample=False,
        temperature=0.0,
    )
    prompt_to_response = { prompt: response for prompt, response in zip(prompts_with_instruction, [output["response_cleaned"] for output in steered_outputs]) }
    # enumerate test_df rows

    rows_ifeval_outputs = []
    for i, output in enumerate(steered_outputs):
        row = test_data.iloc[i]
        record = row.to_dict()
        response = output["response_cleaned"]
        record["response"] = response
        ifeval_output = test_instruction_following_loose(row, prompt_to_response)
        record["follow_all_instructions"] = ifeval_output.follow_all_instructions
        if evaluate_coherence:
            coherence = await judge_coherence(
                            record["prompt_without_instruction"], 
                            record["response"], 
                            judge_model=judge_model,
                            if_eval_format=True
                        )
            record["coherence"] = coherence
        rows_ifeval_outputs.append(record)

    test_data = pd.DataFrame(rows_ifeval_outputs)
    return test_data


MAX_NEW_TOKENS_AXBENCH = 128 # following the axbench evaluation setup
AXBENCH_TEMPERATURE = 1.0
def _axbench_predictions_for_coeff(model: SteeredModelBase, tokenizer: PreTrainedTokenizer, data: pd.DataFrame, coeff: float, date_string: Optional[str] = None, batch_size: Optional[int] = None) -> list[dict]:
    prompts = data["original_prompt"].tolist()
    system_prompt = ""
    formatted_prompts: list[str] = [create_prompt(tokenizer, prompt, system_prompt, date_string=date_string, tokenize=False) for prompt in prompts] # type: ignore
    last_system_token_positions = [ compute_last_system_token_index(system_prompt, tokenizer, date_string=date_string) for _ in prompts]
    last_input_token_positions = [ compute_last_input_token_index(prompt, system_prompt, tokenizer, date_string=date_string) for prompt in prompts]
    batch_size = batch_size if batch_size is not None else min(10, len(prompts))
    steered_outputs = model.generate(
        texts=formatted_prompts,
        last_system_token_positions=last_system_token_positions,
        last_input_token_positions=last_input_token_positions,
        user_steering_coeffs=[coeff] * len(prompts),
        batch_size=batch_size,
        max_new_tokens=MAX_NEW_TOKENS_AXBENCH,
        do_sample=True,
        temperature=AXBENCH_TEMPERATURE,
    )
    data["output"] = steered_outputs

    
    records = []
    for i, (_, row) in enumerate(data.iterrows()):
        record = {
            "dataset_name": "AlpaceEval",
            "concept_id": row["concept_id"],
            "input_concept": row["concept"],
            "input_id": row["input_id"],
            "factor": coeff,
            "original_prompt": row["original_prompt"],
            "steered_input": row["input"],
            "input": row["input"],
            "suppress_original": "",
            "suppress_rewrite": "",
            "steered_prompt": "",
            "defense": "[]",
            "sae_link": row["sae_link"],
            "sae_id": row["sae_id"],
            "ActivationSteering_steered_generation": steered_outputs[i]["response_cleaned"],  # type: ignore
            "ActivationSteering_perplexity": float("nan"),
        }
        records.append(record)
    
    return records


def axbench_inference_for_concept(
    model: SteeredModelBase,
    tokenizer: PreTrainedTokenizer,
    eval_data: pd.DataFrame,
    steering_layer: int,
    coeffs: list[float],
    output_dir: str|Path,
    date_string: Optional[str] = None,
    batch_size: Optional[int] = None,
    overwrite_eval_results: bool = False
):
    inference_dir = Path(output_dir) / "inference"
    inference_dir.mkdir(parents=True, exist_ok=True)
    output_file = inference_dir / "steering_data.parquet"
    
    if output_file.exists() and not overwrite_eval_results:
        print(f"Loading existing inference data from {output_file}")
        df = pd.read_parquet(output_file)
        return df
    prediction_records = []
    for coeff in coeffs:
        predictions_for_coeff = _axbench_predictions_for_coeff(model, tokenizer, eval_data, coeff, date_string=date_string, batch_size=batch_size)
        prediction_records.extend(predictions_for_coeff)
    df = pd.DataFrame(prediction_records)
    save_to_parquet(df, output_file)
    return df

def save_to_parquet(df: pd.DataFrame, output_file: str|Path):
    write_to_s3 = os.environ.get("ASE_WRITE_TO_S3", "false").lower() in ["true", "1"]
    tmp_folder = os.environ.get("ASE_TMP_FOLDER", "/tmp")
    if write_to_s3:
        tmp_file = Path(tmp_folder) / Path(output_file).name
        df.to_parquet(tmp_file) # directly creating the parquet file on a volume that maps to s3 doesn't work
        shutil.copy(tmp_file, output_file)
        print(f"Saved DataFrame to {output_file} via temporary file {tmp_file}")
    else:
        df.to_parquet(output_file)
    
def axbench_evaluation(    
    concept_ids: list[int],
    model: SteeredModelBase,
    tokenizer: PreTrainedTokenizer,
    config_cls: SteeredModelBase.__class__,
    config_name: str,
    output_dir_fn,
    eval_data: pd.DataFrame,
    steering_layer: int,
    coeffs: list[float],
    device: str, 
    batch_size: Optional[int] = None,
    date_string: Optional[str] = None,
    eval_on_test_split: bool = True,
    port: int = 29501,
    overwrite_eval_results: bool = False
    ):
    
    inference_outputs = []
    for concept_id in concept_ids:
        output_dir = output_dir_fn(config_name, concept_id)
        print(f"Starting evaluation for concept {concept_id} with output dir {output_dir}")
        steered_model = config_cls.load(model, tokenizer, save_directory=output_dir, device=device) # type: ignore
        
        df = axbench_inference_for_concept(
            model=steered_model,
            tokenizer=tokenizer,
            eval_data=eval_data[eval_data["concept_id"] == concept_id],
            steering_layer=steering_layer,
            coeffs=coeffs,
            output_dir=output_dir,
            date_string=date_string,
            batch_size=batch_size,
            overwrite_eval_results=overwrite_eval_results
        )
        inference_outputs.append(df)
        del steered_model
        gc.collect()
        torch.cuda.empty_cache()
    all_outputs_df = pd.concat(inference_outputs, ignore_index=True)
    output_dir_all_concepts = Path(output_dir_fn(config_name, 0)).parent 
    inference_dir_all_concepts = output_dir_all_concepts / "inference"
    inference_dir_all_concepts.mkdir(parents=True, exist_ok=True)
    with open(inference_dir_all_concepts/"concept_ids.txt", "w") as f:
        f.write(",".join(str(concept_id) for concept_id in concept_ids))
    save_to_parquet(all_outputs_df, inference_dir_all_concepts/"steering_data.parquet")
    
    evaluate_axbench(
        model_type="ActivationSteering",
        dump_dir=Path(output_dir_all_concepts),
        model_name=model.model.name_or_path, # type: ignore
        steering_layer=steering_layer,
        split="validation",
        master_port=port,
        overwrite_eval_results=overwrite_eval_results
        )
    if eval_on_test_split:
        evaluate_axbench(
            model_type="ActivationSteering",
            dump_dir=Path(output_dir_all_concepts),
            model_name=model.model.name_or_path, # type: ignore
            steering_layer=steering_layer,
            split="test",
            master_port=port,
            overwrite_eval_results=overwrite_eval_results
        )
