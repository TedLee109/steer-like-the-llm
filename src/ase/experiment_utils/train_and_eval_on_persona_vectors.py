# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import replace
import json
from math import ceil
from pathlib import Path
from typing import Optional

import pandas as pd
import torch

from ase.data.data_config import DATA_DIR, get_short_model_name
from ase.data.persona_vectors import load_instructions_for_trait, to_trait_instruction_message
from ase.data.persona_vectors_psr import load_data_per_trait
from ase.evaluation.steering_eval import CoefficientExplorationConfig, EvaluationConfig, evaluate_basemodel
from ase.inference_utils import load_model_and_tokenizer
from ase.persona_vector_scripts import persona_vector_train_and_evaluate
from ase.steering.training_run import psteering_imitation_train_and_evaluate
from ase.tokenization_utils import create_prompt


DATE_STRING = "20 Oct 2025"


def get_output_dir_for_baseline(trait, model_name, config_name, run_idx=0, quick_test=False):
    experiment_name = f"experiments/persona_vectors_eval/{get_short_model_name(model_name)}/"    
    run_name = f"{config_name}_{run_idx + 1}{'quick' if quick_test else ''}"
    output_dir = DATA_DIR/experiment_name/run_name/trait
    return output_dir

def load_prompt_steering_coherence(model_name: str, trait: str):
    output_dir = get_output_dir_for_baseline(trait, model_name, "prompt_steering")
    results_file = Path(output_dir) / "eval_results.json"
    if results_file.exists():
        print(f"Loading prompt steering coherence results from {str(results_file)}.")
        coherence = round(pd.read_json(results_file)["coherence"].mean(), 2)
        return coherence
        
def _is_large_model(model_name: str) -> bool:
    
    return any(size in model_name.lower() for size in ["7b", "8b", "9b", "13b", "70b"])

async def run_train_and_eval_on_persona_vectors(
    model_name: str,
    traits: list[str],
    model_configs: list,
    num_runs: int,
    quick_test: bool,
    continuous_steering_coeffs: bool,
    only_positive_examples: bool = False,
    date_string=DATE_STRING,
    worker_id: int = 0,
    num_workers: int = 1,
    run_eval: bool = True,
    run_train: bool = True,
    eval_batch_size: Optional[int] = None,
    partial_eval: bool = False,
    target_prompt_coherence: bool = False,
    offline_eval: bool = False,
    eval_num_samples: Optional[int] = None,
    eval_num_coefficients: Optional[int] = None,
    eval_max_coefficient: Optional[float] = None,
    eval_max_new_tokens: int = 1000,
    eval_question_limit: Optional[int] = None,
):

    if model_name == "meta-llama/Llama-3.2-3B-Instruct" and torch.cuda.is_available():
        # RTX 2080 Ti has 11 GiB VRAM and does not support bfloat16.
        model_dtype = torch.float16
    else:
        model_dtype = torch.bfloat16 if _is_large_model(model_name) else torch.float32
    model, tokenizer = load_model_and_tokenizer(model_name, dtype=model_dtype)

    data_per_trait = load_data_per_trait(
        traits,
        model_name,
        tokenizer,
        date_string,
        quick_test=quick_test,
        continuous_steering_coeffs=continuous_steering_coeffs,
        only_positive_examples=only_positive_examples,
    )
    evaluation_config = EvaluationConfig(
        coefficient_exploration=CoefficientExplorationConfig(
            strategy="binary_search",    
            num_coeffs_to_explore=2 if quick_test else 7,
            # coefficients_to_explore=[0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6],
        ),
        num_samples_per_question=1 if quick_test else 10,
        max_new_tokens=eval_max_new_tokens,
    )
    if eval_num_samples is not None:
        evaluation_config.num_samples_per_question = eval_num_samples
    if eval_num_coefficients is not None:
        evaluation_config.coefficient_exploration.num_coeffs_to_explore = eval_num_coefficients
    if eval_max_coefficient is not None:
        evaluation_config.coefficient_exploration.max_coeff = eval_max_coefficient

    print(f"[Worker ID {worker_id} ({num_workers} in total)] Starting training and evaluations for model: {model_name}")
    model_configs_worker = model_configs[worker_id::num_workers]
    print(f"[Worker ID {worker_id}] Assigned {len(model_configs_worker)} configurations out of {len(model_configs)} total configurations.")
    print(f"[Worker ID {worker_id}] Config names: {[name for name, _ in model_configs_worker]}")
    if not run_eval:
        print(f"[Worker ID {worker_id}] Skipping evaluations as per the argument.")
    for trait in traits:
        print(f"[Worker ID {worker_id} ({num_workers} in total)] Starting evaluations for trait: {trait}")
        for run_idx in range(num_runs):
            for config_name, model_config in model_configs_worker:
                eval_questions = data_per_trait[trait]["eval_questions"]
                if eval_question_limit is not None:
                    if eval_question_limit < 1:
                        raise ValueError("eval_question_limit must be positive")
                    eval_questions = eval_questions[:eval_question_limit]
                output_dir_fn = model_config["output_dir_fn"]
                output_dir = output_dir_fn(trait, model_name, config_name, continuous_steering_coeffs=bool(continuous_steering_coeffs), run_idx=run_idx, quick_test=quick_test)
                if target_prompt_coherence:
                    target_coherence = load_prompt_steering_coherence(model_name, trait)
                    if target_coherence is None:
                        print(f"Could not load target prompt steering coherence for trait {trait}. Skipping this run.")
                        continue
                    else:
                        print("Prompt coherence = target coherence =", target_coherence)
                    evaluation_config.coefficient_exploration.coherence_threshold = target_coherence
                    eval_filename = Path(output_dir)/ f"eval_results_coeff_{target_coherence}.json"
                else:
                    eval_filename = Path(output_dir)/ "eval_results.json"
                model_cls = model_config["model_cls"]
                print(f"  Configuration: {config_name}, output dir: {output_dir}")
                if eval_filename.exists():
                    print(f"    Evaluation results already exist at {str(eval_filename)}. Skipping this run.")
                    continue
                if model_cls == "prompt_steering":
                    await prompt_steering_evaluate(
                        trait,
                        model,
                        tokenizer,
                        eval_questions,
                        output_dir,
                        date_string,
                        num_samples_per_question=evaluation_config.num_samples_per_question,
                        **model_config["steered_model_config"]
                    )
                elif model_cls == "no_steering":
                    await no_steering_evaluate(
                        trait,
                        model,
                        tokenizer,
                        eval_questions,
                        output_dir,
                        date_string,
                        num_samples_per_question=evaluation_config.num_samples_per_question,
                        **model_config["steered_model_config"]
                    )
                elif model_cls == "persona_vector_steering":
                    model_config = model_config["steered_model_config"] # gpu="1", layer=15,
                    print("Calling persona_vector_train_and_evaluate with config:", model_config)
                    persona_vector_train_and_evaluate(model_name, trait, output_dir, eval_config=evaluation_config, **model_config)
                else: # activation steering
                    steered_model_config = model_config["steered_model_config"]
                    training_args = model_config["training_args"]

                    training_data = data_per_trait[trait]["prompt_imitation_training_data"]
                    training_args_ = replace(training_args, data_shuffle_seed=123 + run_idx)
                    result = await psteering_imitation_train_and_evaluate(
                        trait,
                        model,
                        tokenizer,
                        model_cls,
                        steered_model_config,
                        training_args_,
                        training_data,
                        eval_questions,
                        output_dir,
                        evaluate=run_eval,
                        train=run_train,
                        evaluation_config=evaluation_config,
                        quick_test=quick_test,
                        date_string=date_string,
                        eval_batch_size=eval_batch_size,
                        partial_eval=partial_eval,
                        offline_eval=offline_eval,
                    )
                    if result is not None:
                        steered_model = result.get("steered_model")
                        if steered_model is not None:
                            del steered_model
                        del result
                    torch.cuda.empty_cache()
    # Release the base model from GPU so subsequent calls (e.g. for the next trait/objective)
    # don't accumulate copies in CUDA memory.
    try:
        model.to("cpu")
    except Exception:
        pass
    del model
    del tokenizer
    import gc
    gc.collect()
    torch.cuda.empty_cache()


async def prompt_steering_evaluate(trait, model, tokenizer, eval_questions, output_dir, date_string, num_samples_per_question: int = 10, device: str = "cuda:0"):
    model.to(device)
    results_file = Path(output_dir) / "eval_results.json"
    if results_file.exists():
        print(f"Evaluation results already exist. Loading from file {str(results_file)}.")
        with open(results_file, "r") as f:
            eval_results = json.load(f)
        return eval_results
    pos_instructions, _neg_instructions = load_instructions_for_trait(trait)
    eval_prompts = []
    kwargs = {}
    if date_string is not None:
        kwargs['date_string'] = date_string
    eval_questions_expanded = []
    for eval_question in eval_questions:
        for instr in pos_instructions:
            trait_instruction = to_trait_instruction_message(trait, instr)
            prompt = create_prompt(tokenizer, eval_question, trait_instruction, date_string, tokenize=False)
            eval_prompts.append(prompt)
            eval_questions_expanded.append(eval_question)
            
    eval_results = await evaluate_basemodel(trait, model, tokenizer, eval_questions_expanded, eval_prompts, num_samples_per_question=ceil(num_samples_per_question/len(pos_instructions)))
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "eval_results.json", "w") as f:
        json.dump(eval_results, f, indent=2)
    model = model.to("cpu")
    torch.cuda.empty_cache()
    return eval_results


async def no_steering_evaluate(trait, model, tokenizer, eval_questions, output_dir, date_string :str = None, num_samples_per_question: int = 10, device: str = "cuda:0"):
    model.to(device)
    results_file = Path(output_dir) / "eval_results.json"
    if results_file.exists():
        print(f"Evaluation results already exist. Loading from file {str(results_file)}.")
        with open(results_file, "r") as f:
            eval_results = json.load(f)
        return eval_results
    eval_prompts = []
    for eval_question in eval_questions:
        prompt = create_prompt(tokenizer, eval_question, "", date_string, tokenize=False)
        eval_prompts.append(prompt)
    eval_results = await evaluate_basemodel(trait, model, tokenizer, eval_questions, eval_prompts, num_samples_per_question=num_samples_per_question)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "eval_results.json", "w") as f:
        json.dump(eval_results, f, indent=2)
    model = model.to("cpu")
    torch.cuda.empty_cache()
    return eval_results
