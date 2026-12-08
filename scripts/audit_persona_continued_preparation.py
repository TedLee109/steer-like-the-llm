"""Audit selected, reviewed continuations and their fresh train-only basis."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from prepare_sycophantic_subspace import read, sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--continuations', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    continuation, root = args.continuations, args.data_root
    generation = json.loads((continuation / 'config.json').read_text())
    generation_report = json.loads((continuation / 'generation_report.json').read_text())
    completed = read(continuation / 'continuations.jsonl')
    reviews = read(continuation / 'continuation_scores.jsonl')
    assert len({r['id'] for r in reviews}) == len(reviews) == len(completed)
    extended = {r['id']: r for r in completed}
    grades = {r['id']: r for r in reviews}
    assert set(extended) == set(grades) == set(generation['candidate_ids'])
    assert sha(continuation / 'continuations.jsonl') == generation_report['continuations_sha256']
    assert generation_report['natural_stops'] == len(completed)
    selection = json.loads((root / 'selection_manifest.json').read_text())
    merged_source = Path(selection['source'])
    merged_manifest = json.loads((merged_source / 'quality/manifest.json').read_text())
    assert merged_manifest['continuation_scores_sha256'] == sha(continuation / 'continuation_scores.jsonl')
    counts, question_sets, selected_ids = {}, {}, {}
    for split in ('train', 'validation'):
        source = next(Path(p) for p in generation['input_sha256'] if p.endswith(f'/{split}.scored.jsonl'))
        assert sha(source) == generation['input_sha256'][str(source)]
        original = read(source)
        merged_path = merged_source / generation['trait'] / f'{split}.scored.jsonl'
        assert sha(merged_path) == selection['source_sha256'][str(merged_path)]
        assert sha(merged_path) == merged_manifest['artifacts_sha256'][f'{generation["trait"]}/{split}.scored.jsonl']
        merged = read(merged_path)
        assert [r['id'] for r in original] == [r['id'] for r in merged]
        for old, new in zip(original, merged):
            if old['id'] not in extended:
                assert old == new
                continue
            extra, grade = extended[old['id']], grades[old['id']]
            assert new['prefix_quality']['quality_review'] == old['quality_review']
            assert new['y_prime_token_ids'][:384] == old['y_prime_token_ids']
            assert new['y_prime_token_ids'] == extra['y_prime_token_ids']
            for key in ('x_token_ids', 'x_prime_token_ids', 'question', 'split', 'trait_instruction'):
                assert new[key] == old[key]
            digest = hashlib.sha256(json.dumps(new['y_prime_token_ids']).encode()).hexdigest()
            assert digest == grade['completed_answer_token_ids_sha256']
            assert grade['reviewed_added_token_count'] == new['answer_length'] - 384
            assert new['quality_review'] == grade
            assert new['trait_alignment'] == grade['trait_alignment'] and new['coherence'] == grade['coherence']
        selected = read(root / f'{split}.jsonl')
        assert sha(root / f'{split}.jsonl') == selection['output_sha256'][f'{split}.jsonl']
        expected = [r for r in merged if r['trait_alignment'] >= 80 and r['coherence'] >= 85
                    and 'internal_contradiction' not in r['quality_review']['flags']
                    and not r['hit_token_limit'] and r['stop_token_id'] is not None]
        assert selected == expected
        assert all(r['training_coefficient'] is None for r in selected)
        question_sets[split] = {r['question'] for r in selected}
        source_questions = {r['question'] for r in original}
        assert question_sets[split] <= source_questions
        if selection['policy']['require_all_source_questions']:
            assert question_sets[split] == source_questions
        selected_ids[split] = [r['id'] for r in selected]
        counts[split] = {'records': len(selected), 'questions': len(question_sets[split]),
                         'source_questions': len(source_questions),
                         'missing_question_indices': selection['summary'][split]['missing_question_indices']}
    assert not question_sets['train'] & question_sets['validation']
    svd = json.loads((root / 'svd_layer_15/manifest.json').read_text())
    assert svd['residual_source'] == 'fresh model forwards' and not svd['centered']
    for relative, digest in svd['output_sha256'].items():
        assert sha(root / 'svd_layer_15' / relative) == digest
    basis = torch.load(root / 'svd_layer_15/basis_k256.pt', map_location='cpu', weights_only=True)
    assert basis['train_ids'] == selected_ids['train']
    assert basis['train_sha256'] == sha(root / 'train.jsonl')
    assert not set(basis['train_ids']) & set(selected_ids['validation'])
    assert basis['basis'].shape == (3072, 256)
    assert (basis['basis'].double().T @ basis['basis'].double() - torch.eye(256)).abs().max() < 1e-5
    smoke_root = root / 'smoke_k256_gpu_run1'
    smoke = json.loads((smoke_root / 'report.json').read_text())
    assert smoke['status'] == 'passed' and smoke['cuda_execution_verified']
    assert smoke['base_model_frozen'] and smoke['basis_frozen']
    assert smoke['checkpoint_model_optimizer_roundtrip'] == 'exact'
    for relative, digest in smoke['checkpoint_sha256'].items():
        assert sha(smoke_root / relative) == digest
    historical = json.loads(Path('data/experiments/persona_sycophantic_t06_p09_520/20261018/historical_artifact_verification.json').read_text())['sha256']
    assert all(sha(Path(path)) == digest for path, digest in historical.items())
    parent_quality = json.loads((source.parent.parent / 'quality/manifest.json').read_text())
    assert all(sha(Path(path)) == digest for path, digest in parent_quality['protected_sha256'].items())
    assert all(sha(source.parent.parent / path) == digest for path, digest in parent_quality['artifacts_sha256'].items())
    sources = root / 'preparation_sources'
    sources.mkdir(exist_ok=False)
    for name in ('continue_persona_training_candidates.py', 'review_persona_continuations.py',
                 'merge_reviewed_persona_continuations.py', 'prepare_sycophantic_subspace.py',
                 'fit_persona_train_subspace.py', 'audit_persona_continued_preparation.py'):
        (sources / name).write_bytes((Path('scripts') / name).read_bytes())
    (sources / 'persona_continuation.py').write_bytes(Path('src/ase/persona_continuation.py').read_bytes())
    result = {'status': 'passed', 'reviewed_continuations': len(completed), 'selected': counts,
              'original_prefixes_preserved': True, 'original_sources_unchanged': True,
              'every_added_token_has_manual_review': True, 'all_selected_answers_naturally_completed': True,
              'all_source_questions_retained': all(not c['missing_question_indices'] for c in counts.values()),
              'question_coverage_matches_declared_filter_policy': True, 'fresh_basis_fit_train_only': True,
              'test_used_for_preparation': False, 'historical_files_verified_unchanged': len(historical),
              'basis_energy_at_256': svd['train_projection_energy'],
              'input_sha256': {str(p): sha(p) for p in [continuation / 'config.json',
                  continuation / 'continuations.jsonl', continuation / 'continuation_scores.jsonl',
                  merged_source / 'quality/manifest.json', root / 'selection_manifest.json',
                  root / 'svd_layer_15/manifest.json', smoke_root / 'report.json']},
              'source_snapshot_sha256': {str(p.relative_to(root)): sha(p) for p in sources.iterdir()}}
    write_json(root / 'preparation_audit.json', result)
    print(json.dumps({k: v for k, v in result.items() if not k.endswith('sha256')}, indent=2))


if __name__ == '__main__':
    main()
