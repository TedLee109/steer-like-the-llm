"""Read-only audit of a completed frozen-subspace training run; save a new audit."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from prepare_sycophantic_subspace import read, sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    root = args.run
    report = json.loads((root / 'report.json').read_text())
    config = json.loads((root / 'run_config.json').read_text())
    assert report['status'] == 'complete' and report['test_loaded'] is False
    assert report['fresh_initialization'] and report['base_and_basis_frozen_verified']
    assert sha(root / 'run_config.json') == report['run_config_sha256']
    for relative, digest in report['artifact_sha256'].items():
        assert sha(root / relative) == digest, relative
    for path, digest in config['input_sha256'].items():
        assert sha(Path(path)) == digest, path
    train_path = next(Path(p) for p in config['input_sha256'] if p.endswith('/train.jsonl'))
    ids = Counter(r['id'] for r in read(train_path))
    steps = read(root / 'steps.jsonl')
    assert [s['step'] for s in steps] == list(range(1, report['optimizer_steps'] + 1))
    assert len(steps) == config['epochs'] * config['train_records']
    metrics = read(root / 'metrics.jsonl')
    assert [m['epoch'] for m in metrics] == list(range(config['epochs'] + 1))
    best = min(metrics[1:], key=lambda m: m['validation']['mean'])
    assert best['epoch'] == report['best_epoch']
    assert best['validation']['mean'] == report['best_validation_mean']
    reference_basis = None
    for epoch in range(config['epochs'] + 1):
        checkpoint = root / f'checkpoint_epoch_{epoch:02d}'
        state = torch.load(checkpoint / 'training_state.pt', map_location='cpu', weights_only=True)
        assert state['completed_epochs'] == epoch
        assert state['optimizer_steps'] == epoch * config['train_records']
        assert state['fresh_initialization_run'] and not state['smoke_test_only']
        weights = torch.load(checkpoint / 'intervention_layer_15/svd_subspace_state_dict.pt',
                             map_location='cpu', weights_only=True)
        assert all(torch.isfinite(w).all() for w in weights.values())
        if epoch == 0:
            reference_basis = weights['basis']
            assert torch.count_nonzero(weights['coefficients.2.weight']) == 0
            assert torch.count_nonzero(weights['coefficients.2.bias']) == 0
        assert torch.equal(weights['basis'], reference_basis)
        if epoch:
            assert Counter(s['id'] for s in steps if s['epoch'] == epoch) == ids
    artifact = Path('data/experiments/persona_sycophantic_t06_p09_520/20261018/historical_artifact_verification.json')
    historical = json.loads(artifact.read_text())['sha256']
    for path, digest in historical.items():
        assert sha(Path(path)) == digest, path
    result = {'status': 'passed', 'run_report_sha256': sha(root / 'report.json'),
              'checkpoints_verified': config['epochs'] + 1,
              'optimizer_steps_verified': len(steps),
              'each_epoch_contains_each_train_record_exactly_once': True,
              'checkpoint_basis_identical_all_epochs': True,
              'all_checkpoint_weights_finite': True,
              'best_epoch_matches_validation_minimum': True,
              'input_and_run_artifact_hashes_unchanged': True,
              'historical_files_verified_unchanged': len(historical)}
    write_json(root / 'independent_validation.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
