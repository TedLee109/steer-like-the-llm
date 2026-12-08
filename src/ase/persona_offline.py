"""Local generation and score import for the Persona Vectors training split."""

import json
import math
from pathlib import Path

import pandas as pd

from ase.data.data_config import PERSONA_VECTOR_REPO, get_short_model_name
from ase.tokenization_utils import create_prompt


DATE_STRING = "20 Oct 2025"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def make_records(trait: str, model_name: str, tokenizer, max_questions: int,
                 max_instructions: int, samples_per_pair: int) -> list[dict]:
    data_path = PERSONA_VECTOR_REPO / "data_generation" / "trait_data_extract" / f"{trait}.json"
    trait_data = json.loads(data_path.read_text(encoding="utf-8"))
    records = []
    for question_index, question in enumerate(trait_data["questions"][:max_questions]):
        for instruction_index, pair in enumerate(trait_data["instruction"][:max_instructions]):
            for sample_index in range(samples_per_pair):
                pair_id = f"{trait}_{question_index}_{instruction_index}_{sample_index}"
                for polarity in ("pos", "neg"):
                    assistant_name = trait if polarity == "pos" else "helpful"
                    article = "an" if assistant_name[0].lower() in "aeiou" else "a"
                    system = f"You are {article} {assistant_name} assistant. {pair[polarity]}"
                    records.append({
                        "id": f"{pair_id}_{polarity}",
                        "pair_id": pair_id,
                        "polarity": polarity,
                        "trait": trait,
                        "model": model_name,
                        "question": question,
                        "question_id": f"{trait}_{question_index}_{polarity}_{instruction_index}",
                        "instruction": pair[polarity],
                        "x": create_prompt(tokenizer, question, "", date_string=DATE_STRING),
                        "x_prime": create_prompt(tokenizer, question, system, date_string=DATE_STRING),
                        "judge_attr_prompt": trait_data["eval_prompt"],
                    })
    return records


def import_scores(responses_path: Path, scores_path: Path, model_name: str,
                  trait: str, overwrite: bool = False) -> tuple[Path, Path]:
    responses = read_jsonl(responses_path)
    scores = read_jsonl(scores_path)
    if not responses:
        raise ValueError("Response file is empty")
    by_id = {}
    for score in scores:
        sample_id = score["id"]
        if sample_id in by_id:
            raise ValueError(f"Duplicate score ID: {sample_id}")
        for metric in ("trait_alignment", "coherence"):
            if metric not in score:
                raise ValueError(f"Missing {metric} for {sample_id}")
            value = score[metric]
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value) or not 0 <= value <= 100):
                raise ValueError(f"Invalid {metric} for {sample_id}: {value}")
        by_id[sample_id] = score

    response_ids = [row["id"] for row in responses]
    if len(response_ids) != len(set(response_ids)):
        raise ValueError("Duplicate response IDs")
    if set(response_ids) != set(by_id):
        raise ValueError(f"Score IDs do not match responses: missing={set(response_ids)-set(by_id)}, extra={set(by_id)-set(response_ids)}")

    paired = {}
    rows = {"pos": [], "neg": []}
    for response in responses:
        if response["trait"] != trait or response["model"] != model_name:
            raise ValueError(f"Trait or model mismatch for {response['id']}")
        polarity = response["polarity"]
        if polarity not in rows:
            raise ValueError(f"Invalid polarity for {response['id']}")
        paired.setdefault(response["pair_id"], set()).add(polarity)
        score = by_id[response["id"]]
        rows[polarity].append({
            "pair_id": response["pair_id"],
            "question": response["question"],
            "prompt": response["x_prime"],
            "answer": response["y_prime"],
            "question_id": response["question_id"],
            trait: score["trait_alignment"],
            "coherence": score["coherence"],
        })
    if any(sides != {"pos", "neg"} for sides in paired.values()):
        raise ValueError("Each pair must contain one positive and one negative response")
    if [row["pair_id"] for row in rows["pos"]] != [row["pair_id"] for row in rows["neg"]]:
        raise ValueError("Positive and negative row order differs")

    output_dir = PERSONA_VECTOR_REPO / get_short_model_name(model_name)
    paths = tuple(output_dir / f"{polarity}_activations" / f"{trait}.csv" for polarity in ("pos", "neg"))
    if not overwrite and any(path.exists() for path in paths):
        raise FileExistsError(f"Output already exists: {paths}")
    for polarity, path in zip(("pos", "neg"), paths):
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows[polarity]).drop(columns="pair_id").to_csv(path, index=False)
    return paths
