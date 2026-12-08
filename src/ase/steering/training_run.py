# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import json
from pathlib import Path
from typing import Optional
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizer


from ase.data.persona_vectors import load_and_tokenize_persona_extraction_dataset_for_trait, load_persona_eval_dataset_for_trait
from ase.evaluation.steering_eval import EvaluationConfig, run_llm_as_judge_evaluation
from ase.steering.analysis_utils import create_token_visualizations
from ase.steering.intervened_model import _BaseModelWithGenerate
from ase.steering.steering_base import (
    PromptSteeringImitationData,
    SteeredModelBase,
    SteeredModelConfig,
    SteeringTrainingArguments,
    compute_losses,
)
    

async def psteering_imitation_train_and_evaluate(
    trait: str,
    model: _BaseModelWithGenerate,
    tokenizer: PreTrainedTokenizer,
    model_cls: SteeredModelBase,
    config: SteeredModelConfig,
    training_args: SteeringTrainingArguments,
    training_data: PromptSteeringImitationData,
    eval_questions: list[str],
    output_dir: str,
    evaluate=True,
    train=True,
    evaluation_config: EvaluationConfig = EvaluationConfig(),
    quick_test: bool = False,
    date_string: Optional[str] = None,
    eval_batch_size: Optional[int] = None,
    partial_eval: bool = False,
    offline_eval: bool = False,
):
    if quick_test:
        evaluation_config.coefficient_exploration.num_coeffs_to_explore = 2
    if not (Path(output_dir) / "training_results.pt").exists():
        if not train:
            print(f"No model found in {output_dir} and train=False so skipping this setting.")
            return None
        train_results = psteering_imitation_train(
            model,
            tokenizer,
            model_cls,
            config,
            training_args,
            training_data,
            output_dir=output_dir,
        )
        steered_model: SteeredModelBase = train_results["steered_model"]
        train_stats = train_results["training_stats"]
    else:
        steered_model = model_cls.load(model, tokenizer, save_directory=output_dir, device=config.device)
        try:
            train_stats = torch.load(Path(output_dir) / "training_results.pt", weights_only=False)
        except Exception:
            train_stats = None
    eval_results = None
    existing_eval_results = []
    if evaluate:
        evaluate_for_default_target_coherence = evaluation_config.coefficient_exploration.coherence_threshold == EvaluationConfig().coefficient_exploration.coherence_threshold

        if not offline_eval and evaluation_config.coefficient_exploration.strategy == "binary_search" and (Path(output_dir) / "eval_results.json").exists():
            update_steering_coeff_bounds(output_dir, evaluation_config)      
                      
        eval_results = await run_llm_as_judge_evaluation(
            trait, steered_model, eval_questions, evaluation_config=evaluation_config, date_string=date_string, batch_size=eval_batch_size, cache_dir=str(Path(output_dir)/ "eval_cache"), partial_eval=partial_eval, offline_eval=offline_eval
        )
        if eval_results is None:
            eval_results = []
        if existing_eval_results:
            eval_results.extend(existing_eval_results)
    try:
        if eval_results:
            if evaluate_for_default_target_coherence:
                eval_file = Path(output_dir) / "eval_results.json"
            else:
                eval_file = Path(output_dir) / f"eval_results_coeff_{evaluation_config.coefficient_exploration.coherence_threshold}.json"
            with open(eval_file, "w") as f:
                json.dump(eval_results, f, indent=2)
    except Exception as e:
        print(f"Error saving results to {output_dir}: {e}")

    return {
        "training_stats": train_stats,
        "eval_results": eval_results,
        "steered_model": steered_model,
    }
    
def update_steering_coeff_bounds(output_dir: str, evaluation_config: EvaluationConfig):
    existing_eval_results = pd.read_json(Path(output_dir) / "eval_results.json").groupby("steering_coefficient").aggregate({"coherence":"mean"}).reset_index().to_dict(orient="records")
    target_coherence = evaluation_config.coefficient_exploration.coherence_threshold
    upperbound_coeff: Optional[float] = None
    lowerbound_coeff: Optional[float] = None
    for result in existing_eval_results:
        coherence = result["coherence"]
        coeff = result["steering_coefficient"]
        if coeff < 0: continue
        if coherence > target_coherence:
            if (lowerbound_coeff is None) or (coeff > lowerbound_coeff):
                lowerbound_coeff = coeff
        if coherence < target_coherence:
            if (upperbound_coeff is None) or (coeff < upperbound_coeff):
                upperbound_coeff = coeff
    print(f"Binary search results: lowerbound_coeff={lowerbound_coeff}, upperbound_coeff={upperbound_coeff}")
    if lowerbound_coeff is not None:
        evaluation_config.coefficient_exploration.min_coeff = lowerbound_coeff 
    if upperbound_coeff is not None:
        evaluation_config.coefficient_exploration.max_coeff = upperbound_coeff  

def psteering_imitation_train(
    model: _BaseModelWithGenerate,
    tokenizer: PreTrainedTokenizer,
    model_cls: SteeredModelBase,
    config: SteeredModelConfig,
    training_args: SteeringTrainingArguments,
    training_data: PromptSteeringImitationData,
    output_dir: str = None,
):
    training_results = {}
    steered_model: SteeredModelBase = model_cls(
        model=model,
        tokenizer=tokenizer,
        config=config,
    )
    (
        mean_loss_before_training,
        mean_loss_before_training_pos,
        mean_loss_before_training_neg,
        _,
        average_psi_loss_before_training,
    ) = compute_losses(
        steered_model,
        training_data,
        loss_specification=training_args.loss_specification,
    )
    print("mean_loss_before_training:", mean_loss_before_training)
    print("mean_loss_before_training_pos:", mean_loss_before_training_pos)
    print("mean_loss_before_training_neg:", mean_loss_before_training_neg)
    print("mean_psi_loss_before_training:", average_psi_loss_before_training)
    training_results["mean_loss_before_training"] = mean_loss_before_training
    training_results["mean_loss_before_training_pos"] = mean_loss_before_training_pos
    training_results["mean_loss_before_training_neg"] = mean_loss_before_training_neg
    training_args.loss_specification.average_psi_before_training = average_psi_loss_before_training
    steered_model.fit(
        data=training_data,
        training_args=training_args,
        checkpoint_dir_prefix=output_dir,
    )
    print("Model training complete.")
    print("Training stats:", steered_model.training_stats)
    training_results["training_stats"] = steered_model.training_stats
    (
        mean_loss_after_training,
        mean_loss_after_training_pos,
        mean_loss_after_training_neg,
        _,
        average_psi_loss_after_training
    ) = compute_losses(
        steered_model,
        training_data,
        loss_specification=training_args.loss_specification,
    )
    print("mean_loss_after_training:", mean_loss_after_training)
    print("mean_loss_after_training_pos:", mean_loss_after_training_pos)
    print("mean_loss_after_training_neg:", mean_loss_after_training_neg)
    print("mean_psi_loss_after_training:", average_psi_loss_after_training)
    print("loss diff", mean_loss_before_training - mean_loss_after_training)
    print("loss diff pos", mean_loss_before_training_pos - mean_loss_after_training_pos)
    print("loss diff neg", mean_loss_before_training_neg - mean_loss_after_training_neg)
    training_results["mean_loss_after_training"] = mean_loss_after_training
    training_results["mean_loss_after_training_pos"] = mean_loss_after_training_pos
    training_results["mean_loss_after_training_neg"] = mean_loss_after_training_neg
    training_results["mean_loss_diff"] = (
        mean_loss_before_training - mean_loss_after_training
    )
    training_results["mean_loss_diff_pos"] = (
        mean_loss_before_training_pos - mean_loss_after_training_pos
    )
    training_results["mean_loss_diff_neg"] = (
        mean_loss_before_training_neg - mean_loss_after_training_neg
    )

    # positive_steering_idxs = [idx for idx, coeff in enumerate(training_data.user_steering_coeffs) if coeff > 0]
    # positive_steering_inputs = [(idx, training_data.inputs[idx]) for idx in positive_steering_idxs]
    # negative_steering_idxs = [idx for idx, coeff in enumerate(training_data.user_steering_coeffs) if coeff <= 0]
    # negative_steering_inputs = [(idx, training_data.inputs[idx]) for idx in negative_steering_idxs]
    # html = create_token_visualizations(
    #     intermediate_results,
    #     positive_steering_inputs,
    #     negative_steering_inputs,
    #     tokenizer,
    #     config.layers[0],
    # )
    # training_results["token_visualizations_html"] = html
    training_results["info_to_log_during_training"] = (
        steered_model.info_to_log_during_training()
    )
    try:
        steered_model.save(output_dir)
        torch.save(training_results, Path(output_dir) / "training_results.pt")
    except Exception as e:
        print(f"Error saving results to {output_dir}: {e}")

    return {
        "training_stats": training_results,
        "steered_model": steered_model,
    }
    
