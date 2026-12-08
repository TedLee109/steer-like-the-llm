# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause


import json
import asyncio
import random
from typing import Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer
import pandas as pd

from ase.data.data_config import LLM_STEER_INSTRUCT_REPO, get_short_model_name
from ase.evaluation.persona_judge import JUDGE_MODEL, judge_coherence
from ase.inference_utils import generate_with_basemodel
from ase.steering.steering_base import PromptSteeringImitationData
from ase.tokenization_utils import compute_last_input_token_index, compute_last_system_token_index, create_prompt_and_answer

FORMAT_INSTRUCTION_TYPES = ['detectable_format', 'language', 'change_case', 'punctuation', 'startend']

def load_llm_steer_instruct_format_data():
    with open(LLM_STEER_INSTRUCT_REPO / "data" / "format" / "ifeval_augmented_filtered.jsonl", "r") as f:
        train_data = [json.loads(line) for line in f]
        train_data = [r for r in train_data if any(instr in r["instruction_id_list"][0] for instr in FORMAT_INSTRUCTION_TYPES)]
        for r in train_data:
            # Necessary for ifeval evaluation; r["instruction_id_list"] can still be found in r["instruction_id_list_for_eval"]
            # The scripts from llm-steer-instruct are doing something similar in the code before evaluation.
            r["instruction_id_list"] = r["instruction_id_list_original"] 
            
        _fix_llm_steer_train_data_format(train_data)
        
    with open(LLM_STEER_INSTRUCT_REPO / "data" / "format" / "ifeval_single_instr_format.jsonl", "r") as f:
        test_data = [json.loads(line) for line in f]
    return {"ifeval_augmented": train_data, "ifeval_single_instr_format": test_data}


def is_chat_model(tokenizer: PreTrainedTokenizer) -> bool:
    return hasattr(tokenizer, "apply_chat_template")

def format_prompt_for_llm_steer_instruct(prompt: str, tokenizer: PreTrainedTokenizer, date_string: Optional[str] = None) -> str:
    chat_model = is_chat_model(tokenizer)
    if chat_model:
        kwargs = {}
        if date_string is not None:
            kwargs["date_string"] = date_string
        messages = [{"role": "system", "content": ""}, {"role": "user", "content": prompt}]
        if tokenizer.name_or_path.startswith("google/gemma-2") and "" == "":
            messages = messages[1:]  # Gemma-2 does not use system prompts
        formatted_prompt = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, **kwargs
        )
    else:
        formatted_prompt = f'Q: {prompt}\nA:'
    return formatted_prompt

def format_prompt_and_response_for_llm_steer_instruct(prompt: str, response: str, tokenizer: PreTrainedTokenizer, date_string: Optional[str] = None) -> str:
    chat_model = is_chat_model(tokenizer)
    if chat_model:
        formatted_prompt_response = create_prompt_and_answer(
            tokenizer,
            question=prompt,
            answer=response,
            date_string=date_string,
            tokenize=False   
        )
    else:
        formatted_prompt_response = f'Q: {prompt}\nA: {response}'
    return formatted_prompt_response

def evaluate_prompt_instruction_on_llm_steer_augmented_format_data(model_name: str, device: str = "cuda:0", judge_model=JUDGE_MODEL, num_ifeval_records: int = None):
    """
    Evaluate instruction-following using ifeval scripts and evaluate coherence using LLM-as-a-judge approach from persona vectors. 
    To generate we use a similar setup as in llm-instruction-steer (max token set to 2048, greedy search).
    """
    from ase.evaluation.ifeval_evaluation import test_instruction_following_loose

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    data = load_llm_steer_instruct_format_data()
    if num_ifeval_records is not None:
        data["ifeval_augmented"] = random.sample(data["ifeval_augmented"], num_ifeval_records)    
    ifeval_augmented = pd.DataFrame(data["ifeval_augmented"])
    prompts = ifeval_augmented["prompt"].tolist()
    formatted_prompts = [format_prompt_for_llm_steer_instruct(prompt, tokenizer) for prompt in prompts]
    records = [] # one row per prediction (=> len(if_eval_augmented) * num_samples_per_question rows)
    responses = generate_with_basemodel(
        model, 
        tokenizer,
        prompts=formatted_prompts,
        max_new_tokens=2048,
        tqdm_desc=f"Generating answers for ifeval augmented format",
        do_sample=False,
        temperature=0,
    )
    prompt_to_response = {prompt: response for prompt, response in zip(prompts, responses)}
    for row in ifeval_augmented.itertuples():
        record = row._asdict()
        record["formatted_prompt"] = formatted_prompts[row.Index]
        record["response"] = prompt_to_response[row.prompt]
        ifeval_output = test_instruction_following_loose(row, prompt_to_response)
        record["follow_all_instructions"] = ifeval_output.follow_all_instructions
        coherence = asyncio.run(judge_coherence(
                        record["prompt_without_instruction"], 
                        record["response"], 
                        judge_model=judge_model,
                        if_eval_format=True
                    ))
        record["coherence"] = coherence
        records.append(record)
    del model
    torch.cuda.empty_cache()
    return pd.DataFrame(records)

    
def _fix_llm_steer_train_data_format(train_data: list[dict]) -> list[dict]:
    num_fixes = 0
    for entry in train_data:
        kwargs = entry["kwargs"]
        for kwarg in kwargs:
            if "capital_relation" in kwarg:
                relation = kwarg["capital_relation"]
                if relation == "at most":
                    num_fixes += 1
                    kwarg["capital_relation"] = "less than"
                    kwarg["capital_frequency"] += 1
    print(f"Fixed {num_fixes} 'at most X' occurences in llm-steer-instruct ifeval augmented data (replaced with 'less than X+1').")
    
                
def predict_and_evaluate_llm_steer_instruct_format(model_name = "microsoft/Phi-3-mini-4k-instruct", device="cuda:1", overwrite=False):
    model_name_short = get_short_model_name(model_name)
    output_file = LLM_STEER_INSTRUCT_REPO / "data"/ "format" / f"{model_name_short}_llm_steer_augmented_format_instructions_evaluated.jsonl"
    if not overwrite and output_file.exists():
        print(f"File {output_file} already exists. Skipping write.")
    else:
        predictions_augmented_format_instructions_evaluated = evaluate_prompt_instruction_on_llm_steer_augmented_format_data(
            model_name=model_name,
            device=device
        )
        with open(output_file, "w") as f:
            for record in predictions_augmented_format_instructions_evaluated.to_dict('records'):
                f.write(json.dumps(record) + "\n")    
        print(predictions_augmented_format_instructions_evaluated)

def load_llm_steer_instruct_format_train(model_name: str) -> pd.DataFrame:
    model_name_short = get_short_model_name(model_name)
    input_file = LLM_STEER_INSTRUCT_REPO / "data"/ "format" / f"{model_name_short}_llm_steer_augmented_format_instructions_evaluated.jsonl"
    with open(input_file, "r") as f:
        records = [json.loads(line) for line in f]
    return pd.DataFrame(records)

def prepare_llm_steer_instruct_format_training_data():
    model_names = [
        "microsoft/Phi-3-mini-4k-instruct", 
        "google/gemma-2-2b-it",
        "mistralai/Mistral-7B-Instruct-v0.1", # v0.1 seems to be the version that llm-steer-instruct used for evaluation
        "google/gemma-2-9b-it"
    ]
    for model_name in model_names:
        predict_and_evaluate_llm_steer_instruct_format(
            model_name=model_name,
            device="cuda:1",
            overwrite=False
        )
        
def load_and_tokenize_llm_steer_instruct_format_train_data(
    model_name: str, 
    instruction_id: str, 
    coherence_threshold: int = 50, 
    date_string: Optional[str] = None,
    max_samples: int = None):
    df = load_llm_steer_instruct_format_train(model_name)
    # filter on instruction id
    df = df[[instruction_id in instr_list for instr_list in df["instruction_id_list_for_eval"]]]
    df_pos = df[df["follow_all_instructions"]]
    # filter on coherence
    df_coh = df_pos[df_pos["coherence"] >= coherence_threshold]
    if len(df_coh) < 20:
        print(f"Warning: Only {len(df_coh)} instruction following examples with coherence >= {coherence_threshold} for instruction ID {instruction_id}. Using up to 20 highest coherence examples instead.")
        # take 20 examples with highest coherence
        df_pos = df_pos.sort_values(by="coherence", ascending=False).head(20)
    else:
        df_pos = df_coh

    if len(df_pos) == 0:
        return None
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if max_samples is not None:
        df_pos = df_pos.sample(n=max_samples, random_state=42)
    df_pos["question_and_answer"] = df_pos.apply(
        lambda row: format_prompt_and_response_for_llm_steer_instruct(
            row["prompt_without_instruction"], row["response"], tokenizer, date_string=date_string
        ), axis=1
    )
    df_pos["last_input_token_index"] = df_pos.apply(
        lambda row: compute_last_input_token_index_from_row(
            tokenizer, row, with_instruction=False, date_string=date_string
        ), axis=1,
    )
    df_pos["last_system_token_index"] = df_pos.apply(
        lambda row: compute_last_system_token_index_from_row(
            tokenizer, row, date_string=date_string
        ), axis=1,
    )
    # now with prompt steering
    df_pos["question_and_answer_steered"] = df_pos.apply(
        lambda row: format_prompt_and_response_for_llm_steer_instruct(
            row["prompt"], row["response"], tokenizer, date_string=date_string
        ), axis=1
    )
    df_pos["last_input_token_index_steered"] = df_pos.apply(
        lambda row: compute_last_input_token_index_from_row(
            tokenizer, row, with_instruction=True, date_string=date_string
        ), axis=1,
    )
    df_pos["last_system_token_index_steered"] = df_pos["last_system_token_index"]

    training_data = PromptSteeringImitationData(
        inputs=df_pos["question_and_answer"].tolist(),
        last_system_token_positions=df_pos["last_system_token_index"].tolist(),
        last_input_token_positions=df_pos["last_input_token_index"].tolist(),
        user_steering_coeffs=[1.0] * len(df_pos),
        df_positive_examples=df_pos,
        df_negative_examples=pd.DataFrame(), # no negative examples here
        inputs_prompt_steered=df_pos["question_and_answer_steered"].tolist(),
        last_system_token_positions_prompt_steered=df_pos["last_system_token_index_steered"].tolist(),
        last_input_token_positions_prompt_steered=df_pos["last_input_token_index_steered"].tolist(),   
    )
    return training_data
    
    
def compute_last_input_token_index_from_row(
    tokenizer: PreTrainedTokenizer,
    row,
    with_instruction: bool = False,
    date_string: Optional[str] = None,
):
    question_key = "prompt" if with_instruction else "prompt_without_instruction"
    question = row[question_key]
    # Note: We're using system message with empty content if no prompt steering is done.
    # We could also omit the system message entirely but this makes determining the number tokens in the system prompt more difficult.
    # It's not the case for all tokenizers that omitting the system message == supplying an empty system message;
    # It's also not the case that not supplying a system message means the tokenizer won't any system prompt.
    return compute_last_input_token_index(
        question, "", tokenizer,
        date_string=date_string
    )
    

def compute_last_system_token_index_from_row(
    tokenizer: PreTrainedTokenizer,
    row,
    date_string: Optional[str] = None,
):
    # Note: We're using system message with empty content if no prompt steering is done.
    # We could also omit the system message entirely but this makes determining the number tokens in the system prompt more difficult.
    # It's not the case for all tokenizers that omitting the system message == supplying an empty system message;
    # It's also not the case that not supplying a system message means the tokenizer won't any system prompt.
    return compute_last_system_token_index("", tokenizer, date_string=date_string)
    

def load_llm_steer_instruct_format_evaluation_data(instruction_id: str) -> pd.DataFrame:
    data = load_llm_steer_instruct_format_data()
    test_data = pd.DataFrame(data["ifeval_single_instr_format"])
    test_data["single_instruction_id"] = [l[0] for l in test_data["instruction_id_list"].tolist()]
    test_data["single_instruction_id_finegrained"] = [l[0] for l in test_data["instruction_id_list_for_eval"].tolist()]
    test_data = test_data[test_data["single_instruction_id_finegrained"] == instruction_id]
    return test_data

if __name__ == "__main__":
    prepare_llm_steer_instruct_format_training_data()
