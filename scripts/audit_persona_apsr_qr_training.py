"""Independently audit an all-layer QR run, without loading the base model."""
import argparse
import json
from pathlib import Path
import torch
from ase.steering.focused_steering import FocusedSteeredModelConfig, FocusedSteeringModule
from prepare_sycophantic_subspace import read, sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    root = args.directory
    assert not (root / 'independent_validation.json').exists()
    config = json.loads((root / 'run_config.json').read_text())
    report = json.loads((root / 'report.json').read_text())
    assert report['status'] == 'complete' and config['method'] == 'A-PSR_MSE_QR'
    assert config['layers_to_steer'] == list(range(28))
    assert config['steering_location'] == 'question_and_answer'
    assert not config['loss_specification']['loss_on_response_only']
    assert not config['loss_specification']['normalize_psi_loss']
    assert config['trainable_parameters'] == 172060
    for p, h in config['input_sha256'].items():
        assert sha(Path(p)) == h, p
    for p, h in report['artifact_sha256'].items():
        assert sha(root / p) == h, p
    reference = json.loads(Path(config['matched_reference']).read_text())
    keys = ['model', 'revision', 'trait', 'instruction', 'global_alpha', 'epochs',
            'batch_size', 'optimizer', 'learning_rate', 'weight_decay', 'scheduler',
            'dtype_base', 'dtype_coefficients', 'initialization_seed', 'shuffle_seed',
            'train_records', 'validation_records', 'train_questions', 'validation_questions']
    assert all(config[k] == reference[k] for k in keys)
    data_root = Path(config['matched_reference']).parent.parent
    train = read(data_root / 'train.jsonl')
    validation = read(data_root / 'validation.jsonl')
    assert not {r['question'] for r in train} & {r['question'] for r in validation}
    for row in train + validation:
        assert row['xy_prime_token_ids'][row['last_system_token_index']:] == row['x_prime_y_prime_token_ids'][row['last_system_token_index_prime']:]
    steps = read(root / 'steps.jsonl')
    reference_steps = read(Path(config['matched_reference']).parent / 'steps.jsonl')
    assert [(r['step'], r['epoch'], r['id']) for r in steps] == [(r['step'], r['epoch'], r['id']) for r in reference_steps]
    assert len(steps) == report['optimizer_steps'] == config['epochs'] * len(train)
    generator = torch.Generator().manual_seed(config['shuffle_seed'])
    for epoch in range(1, config['epochs'] + 1):
        ids = [train[i]['id'] for i in torch.randperm(len(train), generator=generator).tolist()]
        assert [r['id'] for r in steps if r['epoch'] == epoch] == ids
    # Replay the original repository's layer construction (including its nested loop).
    checkpoint_config = json.loads((root / 'checkpoint_epoch_00/steered_model_config.json').read_text())
    focused_config = FocusedSteeredModelConfig.from_dict(**checkpoint_config)
    torch.manual_seed(config['initialization_seed'])
    initial = {}
    for _ in focused_config.layers:
        for layer in focused_config.layers:
            initial[layer] = FocusedSteeringModule(focused_config, 3072)
    count = 0
    for epoch in range(config['epochs'] + 1):
        checkpoint = root / f'checkpoint_epoch_{epoch:02d}'
        cfg = json.loads((checkpoint / 'steered_model_config.json').read_text())
        assert cfg == checkpoint_config
        for layer in range(28):
            state = torch.load(checkpoint / f'intervention_layer_{layer}/focused_steering_module_state_dict.pt', map_location='cpu', weights_only=True)
            assert all(torch.isfinite(v).all() for v in state.values())
            if epoch == 0:
                assert all(torch.equal(v, initial[layer].state_dict()[k]) for k, v in state.items())
        training = torch.load(checkpoint / 'training_state.pt', map_location='cpu', weights_only=False)
        assert training['optimizer_steps'] == epoch * len(train)
        assert training['completed_epochs'] == epoch
        if epoch == 0:
            assert not training['optimizer']['state']
        count += 1
    metrics = read(root / 'metrics.jsonl')
    best = min(metrics[1:], key=lambda r: r['validation']['mean'])
    assert report['best_epoch'] == best['epoch']
    historical = json.loads(Path('data/experiments/persona_sycophantic_t06_p09_520/20261018/historical_artifact_verification.json').read_text())['sha256']
    assert all(sha(Path(p)) == h for p, h in historical.items())
    write_json(root / 'independent_validation.json', {
        'status': 'passed', 'checkpoints_verified': count, 'modules_per_checkpoint': 28,
        'original_initialization_replayed_exactly': True, 'initial_optimizer_empty': True,
        'all_checkpoint_weights_finite': True, 'sample_order_matches_v256_every_step': True,
        'optimizer_steps_verified': len(steps), 'matched_recipe_keys': keys,
        'qr_suffix_token_alignment_verified': True, 'input_and_artifact_hashes_unchanged': True,
        'historical_files_verified_unchanged': len(historical),
        'gate_penalty_nonzero_steps': sum(r['gate_regularization'] != 0 for r in steps),
        'training_report_sha256': sha(root / 'report.json'), 'validator_sha256': sha(Path(__file__))})
    print(root, 'passed', count, 'checkpoints;', len(steps), 'updates')


if __name__ == '__main__':
    main()
