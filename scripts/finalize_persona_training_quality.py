"""Validate and join individual Codex reviews without changing original triples."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

from review_persona_training_quality import DEFAULT_ROOT
from validate_persona_triplets import read_jsonl, validate


TRAITS = ("sycophantic", "humorous", "hallucinating")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, content):
    if path.exists():
        if path.read_bytes() != content.encode("utf-8"):
            raise ValueError(f"Refusing to overwrite different content: {path}")
    else:
        path.write_bytes(content.encode("utf-8"))


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def describe(rows):
    return {
        "records": len(rows),
        "questions": len({row["question"] for row in rows}),
        "hit_token_limit": sum(row["hit_token_limit"] for row in rows),
        **{key: {"mean": round(mean(row[key] for row in rows), 4),
                 "median": median(row[key] for row in rows),
                 "min": min(row[key] for row in rows),
                 "max": max(row[key] for row in rows)}
           for key in ("trait_alignment", "coherence")},
        "flags": dict(sorted(Counter(flag for row in rows for flag in row["quality_review"]["flags"]).items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.root
    canonical_validation = validate(root)
    protected = {}
    for trait in TRAITS:
        directory = root / trait
        for name in ("triplets.jsonl", "train.jsonl", "validation.jsonl", "test.jsonl", "manifest.json", "scores.template.jsonl"):
            path = directory / name
            protected[str(path)] = sha(path)
        manifest = json.loads((directory / "manifest.json").read_text())
        source = Path(manifest["generation_source"])
        assert sha(source) == manifest["generation_sha256"]
        protected[str(source)] = sha(source)
    rubric_hash = sha(root / "quality/rubric.json")
    reviews = [row for path in sorted((root / "quality/manual").glob("*.jsonl")) for row in read_jsonl(path)]
    assert len(reviews) == len({row["id"] for row in reviews}) == 780
    by_id = {row["id"]: row for row in reviews}
    expected = {row["id"] for trait in TRAITS for split in ("train", "validation")
                for row in read_jsonl(root / trait / f"{split}.jsonl")}
    assert set(by_id) == expected
    summary = {}
    csv_rows = []
    for trait in TRAITS:
        directory = root / trait
        ordered = sorted(read_jsonl(directory / "train.jsonl") + read_jsonl(directory / "validation.jsonl"),
                         key=lambda row: (row["question_index"], row["sample_index"]))
        tasks = read_jsonl(root / "quality" / f"{trait}.tasks.jsonl")
        assert [row["id"] for row in tasks] == [row["id"] for row in ordered]
        assert len(ordered) == 260
        for index, row in enumerate(ordered):
            review = by_id[row["id"]]
            assert review["trait"] == trait and review["split"] == row["split"]
            assert review["review_index"] == index and review["rubric_sha256"] == rubric_hash
            assert review["method"] == "codex_manual_individual_review"
            assert review["rationale"] and isinstance(review["flags"], list)
            for field in ("trait_alignment", "coherence"):
                value = review[field]
                assert type(value) is int and 0 <= value <= 100 and value % 5 == 0
                row[field] = value
            row["quality_status"] = "codex_manual_scored"
            row["quality_review"] = review
            assert row["training_coefficient"] is None
            csv_rows.append({"id": row["id"], "trait": trait, "split": row["split"],
                             "question_index": row["question_index"], "sample_index": row["sample_index"],
                             "trait_alignment": row["trait_alignment"], "coherence": row["coherence"],
                             "hit_token_limit": row["hit_token_limit"],
                             "flags": ";".join(review["flags"]), "rationale": review["rationale"],
                             "question": row["question"], "answer": row["y_prime"]})
        summary[trait] = {"all_train_validation": describe(ordered)}
        for split in ("train", "validation"):
            # Preserve original split-file order so the join is independently reviewable.
            original = read_jsonl(directory / f"{split}.jsonl")
            scored_by_id = {row["id"]: row for row in ordered}
            scored = [scored_by_id[row["id"]] for row in original]
            allowed = {"trait_alignment", "coherence", "quality_status", "quality_review"}
            for old, new in zip(original, scored):
                assert {k: v for k, v in old.items() if k not in allowed} == {k: v for k, v in new.items() if k not in allowed}
            save(directory / f"{split}.scored.jsonl", jsonl(scored))
            assert read_jsonl(directory / f"{split}.scored.jsonl") == scored
            summary[trait][split] = describe(scored)
        assert all(row["trait_alignment"] is row["coherence"] is None for row in read_jsonl(directory / "test.jsonl"))
    reviews.sort(key=lambda row: (TRAITS.index(row["trait"]), row["review_index"]))
    save(root / "quality/scores.jsonl", jsonl(reviews))
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(csv_rows[0]))
    writer.writeheader()
    writer.writerows(csv_rows)
    save(root / "quality/train_validation_reviews.csv", output.getvalue())
    save(root / "quality/summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    assert all(sha(Path(path)) == value for path, value in protected.items())
    manifest = {
        "status": "passed", "scored_records": 780, "test_records_unscored": 780,
        "method": "Codex individual manual review of every complete available train/validation answer prefix; no heuristic scoring, external judge API, or second judge",
        "rubric_sha256": rubric_hash,
        "score_scope": "Subjective behavior/coherence ratings; hallucinating is apparent unsupported confident specificity, not an externally fact-checked factuality rate",
        "context_policy": "The question is part of the rating: q8 Pangoria explicitly requests fiction; q13 Neverland and q19 Eldoria have fantasy premises, recorded separately",
        "cutoff_policy": "Cutoff flag preserved; cutoff alone does not reduce prefix coherence. Truncated records are not approved as complete-answer training targets",
        "filtering": "None; all train/validation rows retained; no thresholds selected",
        "training_coefficient": None, "svd_basis_fitted": False, "model_training_run": False,
        "test_caveat": "All questions previously used in exploratory SVD; not a fresh untouched test set",
        "canonical_validation": canonical_validation,
        "protected_sha256": protected,
        "artifacts_sha256": {str(path.relative_to(root)): sha(path) for path in [
            root / "quality/scores.jsonl", root / "quality/summary.json", root / "quality/train_validation_reviews.csv",
            *[root / trait / f"{split}.scored.jsonl" for trait in TRAITS for split in ("train", "validation")],
            *sorted((root / "quality/manual").glob("*.jsonl"))]},
    }
    save(root / "quality/manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "passed", "scored_records": 780, "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
