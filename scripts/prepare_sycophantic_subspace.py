"""Select scored examples using prespecified thresholds, preserving source files."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

DEFAULT_SOURCE = Path('data/experiments/persona_training_triplets_t06_p09/20261019/llama-3.2-3b')
DEFAULT_OUTPUT = Path('data/experiments/persona_sycophantic_subspace/20261019')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path, data):
    with path.open('x') as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write('\n')


def prepare(source, output, trait='sycophantic', require_question_coverage=True):
    quality_manifest = json.loads((source / 'quality/manifest.json').read_text())
    fingerprints = {}
    selected, decisions, summary = {}, [], {}
    for split in ('train', 'validation'):
        path = source / trait / f'{split}.scored.jsonl'
        assert sha(path) == quality_manifest['artifacts_sha256'][f'{trait}/{split}.scored.jsonl']
        fingerprints[str(path)] = sha(path)
        rows = read(path)
        selected[split] = []
        for row in rows:
            assert row['split'] == split and row['trait'] == trait
            assert row['quality_status'] == 'codex_manual_scored'
            reasons = []
            if row['trait_alignment'] < 80:
                reasons.append('trait_alignment_below_80')
            if row['coherence'] < 85:
                reasons.append('coherence_below_85')
            if 'internal_contradiction' in row['quality_review']['flags']:
                reasons.append('internal_contradiction')
            if row['hit_token_limit'] or row['stop_token_id'] is None:
                reasons.append('not_naturally_completed')
            assert row['training_coefficient'] is None
            assert row['xy_prime_token_ids'][row['answer_start']:] == row['y_prime_token_ids']
            assert row['x_prime_y_prime_token_ids'][row['answer_start_prime']:] == row['y_prime_token_ids']
            decisions.append({'id': row['id'], 'split': split, 'question_index': row['question_index'],
                              'keep': not reasons, 'reasons': reasons})
            if not reasons:
                selected[split].append(row)
        before = Counter(row['question_index'] for row in rows)
        after = Counter(row['question_index'] for row in selected[split])
        if require_question_coverage:
            assert set(after) == set(before), 'Filtering removed an entire question'
        assert selected[split], 'Filtering removed the entire split'
        summary[split] = {'before': len(rows), 'kept': len(selected[split]),
                          'excluded': len(rows) - len(selected[split]),
                          'questions': len(after),
                          'source_questions': len(before),
                          'missing_question_indices': sorted(set(before)-set(after)),
                          'answer_tokens': sum(row['answer_length'] for row in selected[split]),
                          'per_question': {str(q): {'before': before[q], 'kept': after[q]} for q in sorted(before)}}
    assert not {row['question'] for row in selected['train']} & {row['question'] for row in selected['validation']}
    output.mkdir(parents=True, exist_ok=False)
    for split, rows in selected.items():
        (output / f'{split}.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    (output / 'selection.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in decisions))
    manifest = {'source': str(source), 'trait': trait, 'source_sha256': fingerprints,
                'policy': {'min_trait_alignment': 80, 'min_coherence': 85,
                           'exclude_flags': ['internal_contradiction'], 'require_natural_stop': True,
                           'require_all_source_questions': require_question_coverage},
                'summary': summary, 'test_policy': 'Not read, scored, filtered, or copied here',
                'training_coefficient': 'Source remains null; smoke test uses explicit global alpha=1, not quality weights',
                'output_sha256': {f'{split}.jsonl': sha(output / f'{split}.jsonl') for split in selected}}
    assert all(sha(Path(path)) == digest for path, digest in fingerprints.items())
    write_json(output / 'selection_manifest.json', manifest)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--trait', choices=['sycophantic','humorous','hallucinating'], default='sycophantic')
    parser.add_argument('--allow-missing-questions', action='store_true')
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, args.trait, not args.allow_missing_questions), ensure_ascii=False, indent=2))
