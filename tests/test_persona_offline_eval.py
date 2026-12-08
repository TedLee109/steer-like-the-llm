import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ase.evaluation.steering_eval import (
    CoefficientExplorationConfig,
    EvaluationConfig,
    run_llm_as_judge_evaluation,
)


class FakeSteeredModel:
    def __init__(self):
        self.config = SimpleNamespace(device="cpu")
        self.tokenizer = object()
        self.generation_calls = 0

    def to(self, _device):
        return self

    def eval(self):
        return self

    def generate(self, **kwargs):
        self.generation_calls += 1
        return [{"response": f"answer {self.generation_calls} for {text}"}
                for text in kwargs["texts"]]


class OfflineEvaluationTest(unittest.TestCase):
    def test_binary_search_waits_for_scores_and_resumes_without_regeneration(self):
        model = FakeSteeredModel()
        config = EvaluationConfig(
            coefficient_exploration=CoefficientExplorationConfig(num_coeffs_to_explore=2),
            num_samples_per_question=1,
        )

        def run(cache_dir):
            return asyncio.run(run_llm_as_judge_evaluation(
                "humorous", model, ["question one", "question two"], config,
                cache_dir=str(cache_dir), offline_eval=True,
            ))

        def score(cache_dir, coefficient, coherence):
            directory = cache_dir / "offline" / f"coeff_{coefficient}"
            responses = [json.loads(line) for line in (directory / "responses.jsonl").read_text().splitlines()]
            with (directory / "scores.jsonl").open("w") as handle:
                for row in responses:
                    handle.write(json.dumps({
                        "id": row["id"], "trait_alignment": 85, "coherence": coherence,
                    }) + "\n")

        with tempfile.TemporaryDirectory() as temporary, \
             patch("ase.evaluation.persona_offline_eval.create_prompt", side_effect=lambda _t, q, _s, date_string=None, tokenize=False: q), \
             patch("ase.evaluation.persona_offline_eval.compute_last_system_token_index", return_value=0), \
             patch("ase.evaluation.persona_offline_eval.compute_last_input_token_index", return_value=1), \
             patch("ase.evaluation.persona_offline_eval.load_trait_prompt_template", return_value="{question}: {answer}"):
            cache_dir = Path(temporary)
            self.assertIsNone(run(cache_dir))
            self.assertEqual(model.generation_calls, 1)
            self.assertIsNone(run(cache_dir))
            self.assertEqual(model.generation_calls, 1)

            first_response = json.loads((cache_dir / "offline/coeff_5.0/responses.jsonl").read_text().splitlines()[0])
            (cache_dir / "offline/coeff_5.0/scores.jsonl").write_text(json.dumps({
                "id": first_response["id"], "trait_alignment": 85, "coherence": 90,
            }) + "\n")
            self.assertIsNone(run(cache_dir))
            self.assertEqual(model.generation_calls, 1)

            score(cache_dir, 5.0, 90)
            self.assertIsNone(run(cache_dir))
            self.assertEqual(model.generation_calls, 2)
            self.assertTrue((cache_dir / "offline/coeff_7.5/responses.jsonl").exists())

            score(cache_dir, 7.5, 70)
            results = run(cache_dir)
            self.assertEqual(model.generation_calls, 2)
            self.assertEqual(len(results), 4)
            self.assertEqual({row["steering_coefficient"] for row in results}, {5.0, 7.5})


if __name__ == "__main__":
    unittest.main()
