import unittest
import contextlib
import hashlib
import io
import json
from pathlib import Path
import runpy
import tempfile
from unittest import mock

from ase.persona_triplets import build_triplets, question_splits


class PersonaTripletsTest(unittest.TestCase):
    def test_source_evaluation_remains_test(self):
        extract = [f'extract_{i}' for i in range(20)]
        evaluation = [f'eval_{i}' for i in range(20)]
        split = question_splits(extract, evaluation)
        self.assertEqual(sum(v == 'train' for v in split.values()), 16)
        self.assertEqual(sum(v == 'validation' for v in split.values()), 4)
        self.assertTrue(all(split[q] == 'test' for q in evaluation))
        self.assertEqual(split, question_splits(list(reversed(extract)), evaluation))

    def test_source_overlap_rejected(self):
        with self.assertRaisesRegex(ValueError, 'overlap'):
            question_splits(['same'], ['same'])

    def test_duplicate_response_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unique response IDs'):
            build_triplets([{'id': 'duplicate'}] * 520, None, 'humorous', 'fixed',
                           [], [], {}, 'unused')

    def test_mixed_instructions_rejected_before_tokenization(self):
        extract = [f'extract_{i}' for i in range(20)]
        evaluation = [f'eval_{i}' for i in range(20)]
        rows = [{'id': f'{i}_{sample}', 'question': q, 'sample_index': sample,
                 'trait_instruction': 'different'}
                for i, q in enumerate(extract + evaluation) for sample in range(13)]
        with self.assertRaisesRegex(ValueError, 'Instruction differs'):
            build_triplets(rows, None, 'humorous', 'fixed', extract, evaluation,
                           {'date': '20 Oct 2025'}, 'unused')


class PersonaPreparationCLITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cli = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/build_persona_triplets.py'))

    def test_no_arguments_only_inspects_without_dispatch(self):
        main = self.cli['main']
        with mock.patch.dict(main.__globals__, {'status_main': mock.Mock()}) as patched:
            with mock.patch('subprocess.run') as execute:
                main([])
                patched['status_main'].assert_called_once_with([])
                execute.assert_not_called()

    def test_triples_requires_all_responses_and_never_generates(self):
        command = self.cli['stage_command']
        with self.assertRaisesRegex(ValueError, 'each of the three traits'):
            command('triples', ['--output-root', 'new', '--responses', 'humorous=one'])
        responses = [arg for trait in self.cli['TRAITS'] for arg in ('--responses', f'{trait}=raw/{trait}.jsonl')]
        planned = command('triples', ['--output-root', 'new', *responses])
        self.assertIn('--legacy-build', planned)
        with self.assertRaisesRegex(ValueError, 'generate stage explicitly'):
            command('triples', ['--output-root', 'new', *responses, '--generate-missing-responses'])

    def test_generation_recipe_defaults_and_explicit_overrides(self):
        command = self.cli['stage_command']
        planned = command('generate', ['--trait', 'humorous', '--output', 'new.jsonl'])
        self.assertEqual(planned[planned.index('--temperature') + 1], '.6')
        self.assertEqual(planned[planned.index('--top-p') + 1], '.9')
        planned = command('generate', ['--trait', 'humorous', '--output', 'new.jsonl', '--temperature=1', '--top-p', '1'])
        self.assertNotIn('--temperature', planned)
        self.assertEqual(planned.count('--top-p'), 1)

    def test_dry_run_does_not_start_gpu_or_write_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / 'must_not_exist'
            with mock.patch('subprocess.run') as execute, contextlib.redirect_stdout(io.StringIO()) as output:
                self.cli['main'](['--dry-run', 'continue', '--trait', 'humorous',
                                  '--source', 'existing', '--output', str(destination)])
            execute.assert_not_called()
            self.assertIn('continue_persona_training_candidates.py', output.getvalue())
            self.assertFalse(destination.exists())

    def test_legacy_builder_rejects_implicit_generation_before_model_loading(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / 'new'
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.cli['build_main'](['--output-root', str(destination)])
            self.assertFalse(destination.exists())

    def test_verify_rejects_changed_data_and_misaligned_tokens(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            summary, hashes = {}, {}
            for split in ('train', 'validation'):
                row = {'id': split, 'question': split, 'trait': 'sycophantic',
                       'split': split, 'source_split': 'extraction', 'trait_alignment': 90,
                       'coherence': 90, 'quality_review': {'flags': []},
                       'hit_token_limit': False, 'stop_token_id': 3,
                       'x_token_ids': [1], 'x_prime_token_ids': [1, 2],
                       'y_prime_token_ids': [4], 'xy_prime_token_ids': [1, 4],
                       'x_prime_y_prime_token_ids': [1, 2, 4]}
                path = root / f'{split}.jsonl'
                path.write_text(json.dumps(row) + '\n')
                hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
                summary[split] = {'kept': 1}
            manifest = {'trait': 'sycophantic', 'source': 'scored', 'summary': summary, 'output_sha256': hashes}
            (root / 'selection_manifest.json').write_text(json.dumps(manifest))
            args = ['--trait', 'sycophantic', '--data-root', str(root), '--verify']
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.cli['status_main'](args)
            report = json.loads(output.getvalue())['traits']['sycophantic']
            self.assertTrue(report['selected_data_verified'])
            self.assertFalse(report['basis_verified'])
            self.assertEqual(report['status'], 'selected_basis_not_fitted')
            path = root / 'train.jsonl'
            row = json.loads(path.read_text())
            row['xy_prime_token_ids'] = [999]
            path.write_text(json.dumps(row) + '\n')
            with self.assertRaisesRegex(ValueError, 'Hash mismatch'):
                self.cli['status_main'](args)
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            (root / 'selection_manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'Invalid selected row'):
                self.cli['status_main'](args)


if __name__ == '__main__':
    unittest.main()
