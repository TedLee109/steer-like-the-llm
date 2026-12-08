"""Merge manually reviewed continuations into a new immutable scored source."""
import argparse
import hashlib
import json
from pathlib import Path

from prepare_sycophantic_subspace import read, sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    root = args.directory
    config = json.loads((root / 'config.json').read_text())
    report = json.loads((root / 'generation_report.json').read_text())
    assert sha(root / 'continuations.jsonl') == report['continuations_sha256']
    assert report['status'] == 'complete' and report['still_capped'] == 0
    continuations = read(root / 'continuations.jsonl')
    reviews = read(root / 'continuation_scores.jsonl')
    by_id = {r['id']: r for r in continuations}
    scores = {r['id']: r for r in reviews}
    assert len(by_id) == len(continuations) == len(scores) == len(reviews)
    assert set(by_id) == set(scores) == set(config['candidate_ids'])
    output = root / 'reviewed_source'
    sources = {}
    merged = {}
    for source, digest in config['input_sha256'].items():
        path = Path(source)
        assert sha(path) == digest
        sources[source] = digest
        rows = read(path)
        split = rows[0]['split']
        assert split in ('train', 'validation')
        merged[split] = []
        for parent in rows:
            row = parent
            if parent['id'] in by_id:
                row = dict(by_id[parent['id']])
                score = scores[row['id']]
                assert row['y_prime_token_ids'][:384] == parent['y_prime_token_ids']
                for key, start in [('xy_prime_token_ids', 'answer_start'),
                                   ('x_prime_y_prime_token_ids', 'answer_start_prime')]:
                    assert row[key][:row[start]] == parent[key][:parent[start]]
                    assert row[key][row[start]:] == row['y_prime_token_ids']
                assert row['answer_length'] == len(row['y_prime_token_ids'])
                assert not row['hit_token_limit'] and row['stop_token_id'] is not None
                digest = hashlib.sha256(json.dumps(row['y_prime_token_ids']).encode()).hexdigest()
                assert digest == score['completed_answer_token_ids_sha256']
                assert score['reviewed_added_token_count'] == row['answer_length'] - 384
                row.update(quality_status='codex_manual_scored',
                           trait_alignment=score['trait_alignment'], coherence=score['coherence'],
                           quality_review=score, training_coefficient=None)
            merged[split].append(row)
    assert sum(r['id'] in by_id for rows in merged.values() for r in rows) == len(by_id)
    output.mkdir(exist_ok=False)
    (output / config['trait']).mkdir()
    (output / 'quality').mkdir()
    artifacts = {}
    for split, rows in merged.items():
        relative = f'{config["trait"]}/{split}.scored.jsonl'
        path = output / relative
        with path.open('x') as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        artifacts[relative] = sha(path)
    write_json(output / 'quality/manifest.json', {
        'artifacts_sha256': artifacts,
        'method': 'Original individual prefix reviews retained; every added token manually reviewed',
        'reviewed_continuations': len(scores), 'test_read': False,
        'parent_source_sha256': sources,
        'continuations_sha256': sha(root / 'continuations.jsonl'),
        'continuation_scores_sha256': sha(root / 'continuation_scores.jsonl'),
        'counts': {split: len(rows) for split, rows in merged.items()}})
    assert all(sha(Path(p)) == digest for p, digest in sources.items())
    print(output)


if __name__ == '__main__':
    main()
