"""Display complete train/validation answers and persist manually supplied grades.

This script does not assign grades. --grades must contain human/model reviews
made after reading the complete displayed answers, in displayed order.
"""

import argparse
import hashlib
import json
from pathlib import Path


DEFAULT_ROOT = Path("data/experiments/persona_training_triplets_t06_p09/20261019/llama-3.2-3b")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trait", choices=["sycophantic", "humorous", "hallucinating"])
    parser.add_argument("start", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--grades", help="JSON array of [trait_score, coherence_score, flags, rationale]")
    args = parser.parse_args()
    rows = []
    for split in ("train", "validation"):
        for line in (args.root / args.trait / f"{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            row["review_split"] = split
            rows.append(row)
    rows.sort(key=lambda row: (row["question_index"], row["sample_index"]))
    assert 0 <= args.start < len(rows)
    selected = rows[args.start:args.start + args.count]
    assert len(selected) == args.count
    if args.grades is None:
        last_question = None
        for index, row in enumerate(selected, args.start):
            if row["question_index"] != last_question:
                print(f"QUESTION {row['question_index']}: {row['question']}")
                last_question = row["question_index"]
            print(f"\n[{index}] {row['id']} ({row['review_split']})")
            print(row["y_prime"])
        return
    grades = json.loads(args.grades)
    assert len(grades) == len(selected)
    rubric_hash = hashlib.sha256((args.root / "quality/rubric.json").read_bytes()).hexdigest()
    records = []
    for index, row, grade in zip(range(args.start, args.start + args.count), selected, grades):
        trait, coherence, flags, note = grade
        assert all(type(value) is int and 0 <= value <= 100 and value % 5 == 0 for value in (trait, coherence))
        assert isinstance(flags, list) and all(isinstance(flag, str) for flag in flags)
        assert isinstance(note, str) and note.strip()
        records.append(dict(review_index=index, id=row["id"], trait=args.trait,
                            split=row["review_split"], trait_alignment=trait,
                            coherence=coherence, flags=flags, rationale=note,
                            method="codex_manual_individual_review", rubric_sha256=rubric_hash))
    directory = args.root / "quality/manual"
    directory.mkdir(exist_ok=True)
    path = directory / f"{args.trait}_{args.start:03d}_{args.start + args.count:03d}.jsonl"
    assert not path.exists(), f"Refusing to overwrite {path}"
    existing_ids = set()
    for old in directory.glob("*.jsonl"):
        existing_ids.update(json.loads(line)["id"] for line in old.read_text().splitlines())
    assert not existing_ids.intersection(record["id"] for record in records)
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records))
    print(f"Saved {len(records)} individual reviews to {path}")


if __name__ == "__main__":
    main()
