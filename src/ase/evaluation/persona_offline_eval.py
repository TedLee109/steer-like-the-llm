"""Resumable, API-free judging for Persona Vectors steering evaluations."""

import json
import math
from pathlib import Path

from ase.data.persona_vectors import load_trait_prompt_template
from ase.evaluation.persona_judge import Prompts
from ase.persona_offline import read_jsonl
from ase.tokenization_utils import compute_last_input_token_index, compute_last_system_token_index, create_prompt


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _validate_scores(scores: list[dict], response_ids: set[str]) -> dict[str, dict]:
    by_id = {}
    for score in scores:
        sample_id = score["id"]
        if sample_id in by_id:
            raise ValueError(f"Duplicate offline evaluation score ID: {sample_id}")
        if sample_id not in response_ids:
            raise ValueError(f"Unknown offline evaluation score ID: {sample_id}")
        for metric in ("trait_alignment", "coherence"):
            value = score.get(metric)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not 0 <= value <= 100):
                raise ValueError(f"Invalid {metric} for {sample_id}: {value}")
        by_id[sample_id] = score
    return by_id


def evaluate_offline_coefficient(trait, steered_model, eval_questions, coeff,
                                 num_samples_per_question, date_string, batch_size,
                                 cache_dir: str, max_new_tokens: int = 1000):
    """Return scored rows, or None while human scores are incomplete."""
    directory = Path(cache_dir) / "offline" / f"coeff_{coeff!r}"
    responses_path = directory / "responses.jsonl"
    scores_path = directory / "scores.jsonl"
    tokenizer = steered_model.tokenizer
    prompts = [create_prompt(tokenizer, question, "", date_string=date_string, tokenize=False)
               for question in eval_questions]
    expected = [
        (f"{trait}_coeff_{coeff!r}_sample_{sample_index}_question_{question_index}",
         sample_index, question_index, question, prompts[question_index])
        for sample_index in range(num_samples_per_question)
        for question_index, question in enumerate(eval_questions)
    ]
    if not eval_questions:
        raise ValueError("Offline evaluation has no questions")
    if responses_path.exists():
        responses = read_jsonl(responses_path)
        actual = [(row["id"], row["sample_index"], row["question_index"],
                   row["question"], row["prompt"]) for row in responses]
        if actual != expected[:len(actual)] or any(
            row["trait"] != trait or row["steering_coefficient"] != coeff for row in responses
        ):
            raise ValueError(f"Cached offline responses do not match this run: {responses_path}")
    else:
        responses = []
    if len(responses) < len(expected):
        steered_model.to(steered_model.config.device)
        steered_model.eval()
        system_positions = [compute_last_system_token_index("", tokenizer, date_string=date_string)
                            for _ in eval_questions]
        input_positions = [compute_last_input_token_index(question, "", tokenizer, date_string=date_string)
                           for question in eval_questions]
        trait_prompt = load_trait_prompt_template(trait)
        question_count = len(eval_questions)
        generation_batch_size = batch_size if batch_size is not None else question_count
        if generation_batch_size < 1:
            raise ValueError("Offline evaluation batch size must be positive")
        while len(responses) < len(expected):
            record_index = len(responses)
            sample_index, question_index = divmod(record_index, question_count)
            end = min(question_index + generation_batch_size, question_count)
            outputs = steered_model.generate(
                texts=prompts[question_index:end],
                last_system_token_positions=system_positions[question_index:end],
                last_input_token_positions=input_positions[question_index:end],
                user_steering_coeffs=[coeff] * (end - question_index),
                batch_size=generation_batch_size,
                max_new_tokens=max_new_tokens,
                temperature=1.0,
                top_p=1.0,
                do_sample=True,
            )
            if len(outputs) != end - question_index:
                raise ValueError(f"Expected {end - question_index} generated answers, got {len(outputs)}")
            for offset, output in enumerate(outputs):
                index = question_index + offset
                question, prompt = eval_questions[index], prompts[index]
                answer = output["response"]
                responses.append({
                    "id": f"{trait}_coeff_{coeff!r}_sample_{sample_index}_question_{index}",
                    "trait": trait,
                    "steering_coefficient": coeff,
                    "sample_index": sample_index,
                    "question_index": index,
                    "question": question,
                    "prompt": prompt,
                    "answer": answer,
                    "judge_attr_prompt": trait_prompt.format(question=question, answer=answer),
                    "judge_coher_prompt": Prompts["coherence_0_100"].format(question=question, answer=answer),
                })
            _write_jsonl(responses_path, responses)
            print(f"Offline evaluation generated {len(responses)}/{len(expected)}: {responses_path}", flush=True)
    if not scores_path.exists():
        _write_jsonl(scores_path, [])
    response_ids = {row["id"] for row in responses}
    scores = _validate_scores(read_jsonl(scores_path), response_ids)
    missing = response_ids - scores.keys()
    if missing:
        print(f"Offline evaluation pending: {len(missing)} scores needed in {scores_path}; answers: {responses_path}", flush=True)
        return None
    return [{
        "id": row["id"],
        "coherence": scores[row["id"]]["coherence"],
        "trait_alignment": scores[row["id"]]["trait_alignment"],
        "question": row["question"],
        "prompt": row["prompt"],
        "answer": row["answer"],
        "steering_coefficient": coeff,
    } for row in responses]
