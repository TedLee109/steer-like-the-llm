"""Independently audit completed triples and their question-level splits."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def validate(root):
    result = {}
    for trait in ('sycophantic', 'humorous', 'hallucinating'):
        directory = root / trait
        rows = read_jsonl(directory / 'triplets.jsonl')
        manifest = json.loads((directory / 'manifest.json').read_text())
        assert len(rows) == len({r['id'] for r in rows}) == 520
        assert set(Counter(r['question'] for r in rows).values()) == {13}
        assert hashlib.sha256((directory / 'triplets.jsonl').read_bytes()).hexdigest() == manifest['triplets_sha256']
        split_questions = {}
        for split, expected in [('train', 208), ('validation', 52), ('test', 260)]:
            subset = [r for r in rows if r['split'] == split]
            assert len(subset) == expected
            assert subset == read_jsonl(directory / f'{split}.jsonl')
            split_questions[split] = {r['question'] for r in subset}
        assert not split_questions['train'] & split_questions['validation']
        assert not split_questions['train'] & split_questions['test']
        assert not split_questions['validation'] & split_questions['test']
        assert len(set.union(*split_questions.values())) == 40
        for row in rows:
            assert row['trait'] == trait
            assert row['trait_instruction'] == manifest['instruction']
            assert row['x_prime'].replace(row['trait_instruction'], '', 1) == row['x']
            assert 'Today Date: 20 Oct 2025' in row['x']
            assert row['xy_prime_token_ids'] == row['x_token_ids'] + row['y_prime_token_ids']
            assert row['x_prime_y_prime_token_ids'] == row['x_prime_token_ids'] + row['y_prime_token_ids']
            assert row['answer_start'] == len(row['x_token_ids'])
            assert row['answer_start_prime'] == len(row['x_prime_token_ids'])
            assert row['answer_length'] == len(row['y_prime_token_ids']) > 0
            if row['hit_token_limit']:
                assert row['answer_length'] == row['generation']['max_new_tokens']
            assert row['quality_status'] == 'unscored'
            assert row['trait_alignment'] is row['coherence'] is row['training_coefficient'] is None
            assert (row['source_split'] == 'evaluation') == (row['split'] == 'test')
        scores = read_jsonl(directory / 'scores.template.jsonl')
        assert [r['id'] for r in scores] == [r['id'] for r in rows]
        result[trait] = {'records': len(rows), 'questions': 40,
                         'answer_tokens': sum(r['answer_length'] for r in rows),
                         'hit_token_limit': sum(r['hit_token_limit'] for r in rows),
                         'split_records': dict(Counter(r['split'] for r in rows)),
                         'status': 'passed'}
    return result


def validate_continuation(root, parent):
    config = json.loads((root / 'continuation_config.json').read_text())
    actual = {str(p.relative_to(parent)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(parent.rglob('*')) if p.is_file()}
    assert actual == config['parent_fingerprints'], 'Parent dataset changed'
    total_budget = config['max_total_answer_tokens']
    allowed = {'y_prime_token_ids', 'y_prime', 'answer_length', 'xy_prime_token_ids',
               'x_prime_y_prime_token_ids', 'stop_token_id', 'hit_token_limit', 'generation',
               'generation_source', 'continuation', 'quality_status', 'trait_alignment',
               'coherence', 'training_coefficient'}
    summaries = {}
    for trait in ('sycophantic', 'humorous', 'hallucinating'):
        originals = read_jsonl(parent / trait / 'triplets.jsonl')
        updated = read_jsonl(root / trait / 'triplets.jsonl')
        assert [r['id'] for r in originals] == [r['id'] for r in updated]
        continued = 0
        for old, new in zip(originals, updated):
            if not old['hit_token_limit']:
                assert old == new, 'Untruncated record was altered'
                continue
            continued += 1
            assert new['y_prime_token_ids'][:old['answer_length']] == old['y_prime_token_ids']
            assert new['answer_length'] <= total_budget
            assert new['generation']['max_new_tokens'] == total_budget
            assert new['continuation']['original_generation'] == old['generation']
            assert new['continuation']['original_answer_length'] == old['answer_length']
            assert {k: v for k, v in old.items() if k not in allowed} == {k: v for k, v in new.items() if k not in allowed}
            if new['hit_token_limit']:
                assert new['answer_length'] == total_budget and new['stop_token_id'] is None
            else:
                assert new['stop_token_id'] is not None
        summaries[trait] = {'prefixes_preserved': continued,
                            'unchanged_complete_records': len(originals) - continued,
                            'remaining_truncated': sum(r['hit_token_limit'] for r in updated)}
    return summaries


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--parent-root', type=Path)
    args = parser.parse_args()
    result = validate(args.root)
    if args.parent_root:
        result['continuation_checks'] = validate_continuation(args.root, args.parent_root)
    print(json.dumps(result, indent=2))
