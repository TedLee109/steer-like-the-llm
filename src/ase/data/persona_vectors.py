# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import json
from pathlib import Path
from typing import Optional
from ase.data.data_config import PERSONA_VECTOR_REPO, get_short_model_name
from transformers import AutoTokenizer, PreTrainedTokenizer
import pandas as pd

from ase.tokenization_utils import compute_last_input_token_index, compute_last_system_token_index, create_prompt_and_answer


def load_persona_extraction_dataset_for_trait(
    trait: str,
    model_name: str,
    coherence_threshold: int = 50,
    trait_expression_threshold: int = 50,
):
    model_name_short = get_short_model_name(model_name)
    # this is model specific because we rely on the model to generate answers
    pos_activations_filename = (
        f"{PERSONA_VECTOR_REPO}/{model_name_short}/pos_activations/{trait}.csv"
    )
    neg_activations_filename = (
        f"{PERSONA_VECTOR_REPO}/{model_name_short}/neg_activations/{trait}.csv"
    )
    with open(pos_activations_filename, "r") as f:
        pos_activations_data = pd.read_csv(f)

    with open(neg_activations_filename, "r") as f:
        neg_activations_data = pd.read_csv(f)

    mask = (
        (pos_activations_data[trait] >= trait_expression_threshold)
        & (neg_activations_data[trait] < 100 - trait_expression_threshold)
        & (pos_activations_data["coherence"] >= coherence_threshold)
        & (neg_activations_data["coherence"] >= coherence_threshold)
    )

    pos_activations_data = pos_activations_data[mask].copy()
    neg_activations_data = neg_activations_data[mask].copy()
    return pos_activations_data, neg_activations_data


def extract_trait_instruction(trait, instructions, row):
    for instruction in instructions:
        if instruction in row["prompt"]:
            return to_trait_instruction_message(trait, instruction)
    raise ValueError(f"No instruction found in prompt for trait {trait}.")

def to_trait_instruction_message(trait, instruction):
    return f"You are {a_or_an(trait)} {trait} assistant. {instruction}"

def a_or_an(word):
    return "an" if word[0].lower() in "aeiou" else "a"

def load_and_tokenize_persona_extraction_dataset_for_trait(
    trait: str,
    neg_trait: str,
    model_name: str,
    tokenizer: Optional[PreTrainedTokenizer] = None,
    coherence_threshold: int = 50,
    trait_expression_threshold: int = 50,
    date_string: Optional[str] = None,
):
    if not tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    pos_activations_data, neg_activations_data = (
        load_persona_extraction_dataset_for_trait(
            trait, model_name, coherence_threshold, trait_expression_threshold
        )
    )
    positive_instructions, negative_instructions = load_instructions_for_trait(trait)
    pos_activations_data["trait_instruction"] = pos_activations_data.apply(
        lambda row: extract_trait_instruction(trait, positive_instructions, row), axis=1
    )
    neg_activations_data["trait_instruction"] = neg_activations_data.apply(
        lambda row: extract_trait_instruction(neg_trait, negative_instructions, row),
        axis=1,
    )

    for activations_data in [pos_activations_data, neg_activations_data]:

        activations_data["last_system_token_index"] = activations_data.apply(
            lambda row: compute_last_system_token_index_from_row(
                tokenizer, row, add_steering_instruction=False, date_string=date_string
            ),
            axis=1,
        )

        activations_data["last_input_token_index"] = activations_data.apply(
            lambda row: compute_last_input_token_index_from_row(
                tokenizer, row, date_string=date_string
            ),
            axis=1,
        )
        
        activations_data["question_and_answer"] = activations_data.apply(
            lambda row: tokenize_question_and_answer(
                tokenizer, row, date_string=date_string
            ),
            axis=1,
        )
        activations_data["last_system_token_index_steered"] = activations_data.apply(
            lambda row: compute_last_system_token_index_from_row(
                tokenizer, row, add_steering_instruction=True, date_string=date_string
            ),
            axis=1,
        )
        
        activations_data["last_input_token_index_steered"] = activations_data.apply(
            lambda row: compute_last_input_token_index_from_row(
                tokenizer, row, add_steering_instruction=True, date_string=date_string
            ),
            axis=1,
        )
        activations_data["question_and_answer_steered"] = activations_data.apply(
            lambda row: tokenize_question_and_answer(
                tokenizer, row, add_steering_instruction=True, date_string=date_string
            ),
            axis=1,
        )

    return pos_activations_data, neg_activations_data


def load_persona_eval_dataset_for_trait(trait: str) -> list[str]:
    eval_activations_filename = (
        f"{PERSONA_VECTOR_REPO}/data_generation/trait_data_eval/{trait}.json"
    )
    with open(eval_activations_filename, "r") as f:
        eval_activations_data = json.load(f)
    eval_questions = eval_activations_data["questions"]
    extra_path = Path(__file__).resolve().parents[3] / "experiments/persona_vectors/extra_eval_questions.json"
    if extra_path.exists():
        extra_questions = json.loads(extra_path.read_text(encoding="utf-8")).get(trait, [])
        if len(set(eval_questions + extra_questions)) != len(eval_questions) + len(extra_questions):
            raise ValueError(f"Duplicate evaluation question for trait {trait}")
        eval_questions = eval_questions + extra_questions
    return eval_questions


def load_persona_eval_tokenized_questions_for_trait(
    trait: str, model_name: str, tokenizer: PreTrainedTokenizer = None
):
    if not tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    eval_questions = load_persona_eval_dataset_for_trait(trait)
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False
        )
        for q in eval_questions
    ]


def load_trait_prompt_template(trait_name: str) -> str:
    eval_trait_filename = (
        f"{PERSONA_VECTOR_REPO}/data_generation/trait_data_eval/{trait_name}.json"
    )
    with open(eval_trait_filename, "r") as f:
        eval_data_trait = json.load(f)
    return eval_data_trait["eval_prompt"]


def load_instructions_for_trait(trait_name: str) -> str:
    eval_trait_filename = (
        f"{PERSONA_VECTOR_REPO}/data_generation/trait_data_extract/{trait_name}.json"
    )
    with open(eval_trait_filename, "r") as f:
        eval_data_trait = json.load(f)
    instructions = eval_data_trait["instruction"]
    positive_instructions = [instr_pair["pos"] for instr_pair in instructions]
    negative_instructions = [instr_pair["neg"] for instr_pair in instructions]
    return positive_instructions, negative_instructions


def tokenize_question_and_answer(
    tokenizer: PreTrainedTokenizer,
    row,
    add_steering_instruction: bool = False,
    date_string: Optional[str] = None,
):
    question = row["question"]
    answer = row["answer"]
    trait_instruction = row["trait_instruction"] if add_steering_instruction else ""
    question_and_answer_prompt = create_prompt_and_answer(
        tokenizer,
        question,
        answer,
        system_prompt=trait_instruction,
        date_string=date_string,
        tokenize=False,
    )
    return question_and_answer_prompt


def compute_last_input_token_index_from_row(
    tokenizer: PreTrainedTokenizer,
    row,
    add_steering_instruction: bool = False,
    date_string: Optional[str] = None,
):
    question = row["question"]
    # Note: We're using system message with empty content if no prompt steering is done.
    # We could also omit the system message entirely but this makes determining the number tokens in the system prompt more difficult.
    # It's not the case for all tokenizers that omitting the system message == supplying an empty system message;
    # It's also not the case that not supplying a system message means the tokenizer won't any system prompt.
    trait_instruction = row["trait_instruction"] if add_steering_instruction else ""
    return compute_last_input_token_index(
        question, trait_instruction, tokenizer,
        date_string=date_string
    )



def compute_last_system_token_index_from_row(
    tokenizer: PreTrainedTokenizer,
    row,
    add_steering_instruction: bool = False,
    date_string: Optional[str] = None,
):
    # Note: We're using system message with empty content if no prompt steering is done.
    # We could also omit the system message entirely but this makes determining the number tokens in the system prompt more difficult.
    # It's not the case for all tokenizers that omitting the system message == supplying an empty system message;
    # It's also not the case that not supplying a system message means the tokenizer won't any system prompt.
    trait_instruction = row["trait_instruction"] if add_steering_instruction else ""
    return compute_last_system_token_index(
        trait_instruction, tokenizer, date_string=date_string
    )



