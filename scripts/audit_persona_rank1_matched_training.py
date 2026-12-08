"""Audit matched-data rank-1 training, original initialization, and identical batch order."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from ase.steering.focused_steering import FocusedSteeredModelConfig, FocusedSteeringModule
from prepare_sycophantic_subspace import read, sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--training-log', type=Path, help='Optional completed run log to archive')
    args = parser.parse_args()
    root = args.run
    torch.set_num_threads(4)
    cfg = json.loads((root/'run_config.json').read_text())
    report = json.loads((root/'report.json').read_text())
    reference_path = Path(cfg['matched_reference'])
    ref = json.loads(reference_path.read_text())
    assert report['status']=='complete' and cfg['rank']==1 and report['test_loaded'] is False
    assert report['base_frozen_verified'] and report['smoke_reinitialization_exact']
    assert report['run_config_sha256']==sha(root/'run_config.json')
    for name,digest in report['artifact_sha256'].items():
        assert sha(root/name)==digest, name
    for path,digest in cfg['input_sha256'].items():
        assert sha(Path(path))==digest, path
    keys = ['model','revision','trait','instruction','layers_to_steer','loss_specification','boundary',
            'global_alpha','epochs','batch_size','gradient_accumulation_steps','optimizer',
            'learning_rate','weight_decay','scheduler','gradient_clipping','gradient_scaling',
            'dtype_base','dtype_coefficients','initialization_seed','shuffle_seed',
            'train_records','validation_records','train_questions','validation_questions']
    assert all(cfg[k]==ref[k] for k in keys)
    train_path = next(Path(p) for p in cfg['input_sha256'] if p.endswith('/train.jsonl'))
    ids = Counter(r['id'] for r in read(train_path))
    steps = read(root/'steps.jsonl')
    ref_steps = read(reference_path.parent/'steps.jsonl')
    assert [(s['step'],s['epoch'],s['id']) for s in steps] == [(s['step'],s['epoch'],s['id']) for s in ref_steps]
    assert len(steps)==report['optimizer_steps']==cfg['epochs']*cfg['train_records']
    history = read(root/'metrics.jsonl')
    assert [h['epoch'] for h in history]==list(range(cfg['epochs']+1))
    best = min(history[1:],key=lambda h:h['validation']['mean'])
    assert best['epoch']==report['best_epoch']
    assert best['validation']['mean']==report['best_validation_mean']
    for epoch in range(cfg['epochs']+1):
        checkpoint = root/f'checkpoint_epoch_{epoch:02d}'
        state = torch.load(checkpoint/'training_state.pt',map_location='cpu',weights_only=True)
        weights = torch.load(checkpoint/'intervention_layer_15/focused_steering_module_state_dict.pt',
                             map_location='cpu',weights_only=True)
        assert state['completed_epochs']==epoch and state['optimizer_steps']==cfg['train_records']*epoch
        assert state['fresh_initialization_run'] and not state['smoke_test_only']
        assert sum(t.numel() for t in weights.values())==cfg['trainable_parameters']==6145
        assert all(torch.isfinite(t).all() for t in weights.values())
        if epoch==0:
            assert not state['optimizer']['state']
            config = FocusedSteeredModelConfig.from_dict(**json.loads((checkpoint/'steered_model_config.json').read_text()))
            torch.manual_seed(cfg['initialization_seed'])
            fresh = FocusedSteeringModule(config,3072)
            assert all(torch.equal(t,fresh.state_dict()[name]) for name,t in weights.items())
        else:
            assert Counter(s['id'] for s in steps if s['epoch']==epoch)==ids
    historical = json.loads(Path('data/experiments/persona_sycophantic_t06_p09_520/20261018/historical_artifact_verification.json').read_text())['sha256']
    assert all(sha(Path(p))==digest for p,digest in historical.items())
    if args.training_log is not None:
        with (root/'training.log').open('xb') as handle:
            handle.write(args.training_log.read_bytes())
    audit = {'status':'passed','checkpoints_verified':cfg['epochs']+1,'optimizer_steps_verified':len(steps),
        'train_validation_data_and_recipe_match_svd_reference':True,
        'all_train_ids_and_shuffle_order_match_svd_reference':True,
        'original_rank1_initialization_replayed_exactly':True,'initial_optimizer_empty':True,
        'all_checkpoint_weights_finite':True,'trainable_parameters':6145,
        'gate_penalty_nonzero_steps':sum(s['gate_regularization']>0 for s in steps),
        'gate_penalty_max':max(s['gate_regularization'] for s in steps),
        'input_and_checkpoint_hashes_unchanged':True,'historical_files_verified_unchanged':len(historical),
        'training_report_sha256':sha(root/'report.json'),'validator_sha256':sha(Path(__file__))}
    write_json(root/'independent_validation.json',audit)
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
