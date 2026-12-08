"""Fresh all-layer A-PSR MSE|QR on the existing selected persona triples.

Uses original PSI loss, archived token IDs, batch size one, and epoch-wise
validation. No test examples or previous steering checkpoints are loaded.
"""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

from ase.steering.steering_base import LossSpecification, forward_pass_prompt_steering_imitation
from ase.steering.focused_steering import FocusedSteeredModelConfig, FocusedSteeredModel
from prepare_sycophantic_subspace import DEFAULT_OUTPUT, read, sha, write_json
from smoke_persona_svd_subspace import batch


def append_jsonl(path, row):
    with path.open('a') as handle:
        handle.write(json.dumps(row) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=123)
    args = parser.parse_args()
    if not args.device.startswith('cuda') or args.epochs < 1 or args.learning_rate <= 0:
        parser.error('This runner requires a CUDA device, positive epochs and learning rate')
    torch.set_num_threads(4)
    torch.cuda.set_device(args.device)
    torch.ones(1, device=args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = args.data_root
    selection = json.loads((root / 'selection_manifest.json').read_text())
    fingerprints = {str(root / f'{split}.jsonl'): sha(root / f'{split}.jsonl') for split in ('train', 'validation')}
    assert all(fingerprints[str(root / name)] == digest for name, digest in selection['output_sha256'].items())
    train_rows, validation_rows = [read(root / f'{split}.jsonl') for split in ('train', 'validation')]
    assert len(train_rows) == selection['summary']['train']['kept'] > 0
    assert len(validation_rows) == selection['summary']['validation']['kept'] > 0
    assert all(row['trait'] == selection['trait'] for row in train_rows + validation_rows)
    assert not {r['question'] for r in train_rows} & {r['question'] for r in validation_rows}
    for split, rows in [('train', train_rows), ('validation', validation_rows)]:
        assert all(row['split'] == split and row['source_split'] == 'extraction' for row in rows)
        for row in rows:
            assert not row['hit_token_limit'] and row['stop_token_id'] is not None
            assert row['xy_prime_token_ids'] == row['x_token_ids'] + row['y_prime_token_ids']
            assert row['x_prime_y_prime_token_ids'] == row['x_prime_token_ids'] + row['y_prime_token_ids']
            assert row['answer_start'] == row['last_input_token_index'] + 1
            assert row['answer_start_prime'] == row['last_input_token_index_prime'] + 1
            assert row['xy_prime_token_ids'][row['last_system_token_index']:] == row['x_prime_y_prime_token_ids'][row['last_system_token_index_prime']:]
    reference_path = root / 'training_k256_30ep_gpu_run1/run_config.json'
    reference = json.loads(reference_path.read_text())
    assert reference['trait'] == selection['trait']
    assert reference['train_records'] == len(train_rows) and reference['validation_records'] == len(validation_rows)
    for path, digest in fingerprints.items():
        assert reference['input_sha256'][path] == digest
    assert reference['learning_rate'] == args.learning_rate and reference['epochs'] == args.epochs
    assert reference['initialization_seed'] == args.seed and reference['shuffle_seed'] == args.seed
    fingerprints[str(reference_path)] = sha(reference_path)
    row0 = train_rows[0]
    snapshot = snapshot_download(row0['model'], revision=row0['model_revision'], local_files_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    source_paths = [Path(__file__), Path('scripts/smoke_persona_svd_subspace.py'),
                    Path('src/ase/steering/focused_steering.py'),
                    Path('src/ase/steering/steering_base.py'), Path('src/ase/steering/intervened_model.py'),
                    Path('src/ase/steering/constant_steering.py')]
    source_dir = args.output / 'sources'
    source_dir.mkdir()
    for path in source_paths:
        (source_dir / path.name).write_bytes(path.read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    print('Loading fresh base model', flush=True)
    base = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
                                               torch_dtype=torch.float16).to(args.device).eval()
    base.requires_grad_(False)
    base.config.use_cache = False
    assert base.config.num_hidden_layers == 28 and base.config.hidden_size == 3072
    assert all(r['model_revision'] == row0['model_revision'] and r['model'] == row0['model']
               and r['trait_instruction'] == row0['trait_instruction'] for r in train_rows + validation_rows)
    base_versions = {name: p._version for name, p in base.named_parameters()}
    # Set coefficient initialization RNG after model loading, independently of
    # pretrained model constructor RNG consumption and the earlier smoke run.
    torch.manual_seed(args.seed)
    layers = list(range(base.config.num_hidden_layers))
    assert len(layers) == 28
    config = FocusedSteeredModelConfig(layers=layers, device=args.device,
        steering_location='question_and_answer', steering_rank=1, dtype=torch.float32,
        use_location_bias=True, location_activation_fn='relu',
        use_steering_coeff_bias=False, regularization_coefficient=0.1)
    steered = FocusedSteeredModel(base, tokenizer, config)
    steered.to(args.device)
    module = torch.nn.ModuleDict({str(l): steered.layer_to_intervention[l][1] for l in layers})
    parameters = list(module.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=1e-4)
    total_steps = args.epochs * len(train_rows)
    scheduler = get_scheduler('linear', optimizer=optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    shuffle = torch.Generator().manual_seed(args.seed)
    loss_spec = LossSpecification(objective='prompt_steering_imitation', layers_to_imitate='all',
                                  loss_on_response_only=False, normalize_psi_loss=False)
    run_config = {'model': row0['model'], 'revision': row0['model_revision'], 'snapshot': snapshot,
        'trait': selection['trait'], 'instruction': row0['trait_instruction'], 'method': 'A-PSR_MSE_QR', 'layers_to_steer': layers, 'steering_location': 'question_and_answer',
        'loss_specification': asdict(loss_spec), 'loss_aggregation': 'sum MSE over 28 decoder outputs, mean over aligned tokens and examples',
        'boundary': 'legacy question_and_answer: last system token through question and response; identical shared suffix token IDs verified',
        'rank': 1, 'trainable_parameters': sum(p.numel() for p in parameters),
        'coefficient_function': 'alpha * ReLU(w_gate h + b_gate) * v; original PyTorch Linear initialization',
        'base_model_frozen': True, 'location_fit_gate': True, 'gate_regularization_coefficient': 0.1,
        'training_objective': 'raw QR PSI + sum over 28 layers of 0.1 * ReLU(1 - sum_QR_boundary gate)',
        'global_alpha': 1.0, 'quality_scores_as_coefficients': False,
        'epochs': args.epochs, 'batch_size': 1, 'gradient_accumulation_steps': 1,
        'optimizer': 'AdamW', 'learning_rate': args.learning_rate, 'weight_decay': 1e-4,
        'scheduler': 'linear decay to zero, no warmup', 'gradient_clipping': None,
        'gradient_scaling': False, 'dtype_base': 'float16', 'dtype_coefficients': 'float32',
        'initialization_seed': args.seed, 'shuffle_seed': args.seed,
        'initialization': 'fresh rank-1 vector and gate after isolated smoke; seed reset and initial tensors verified exact; empty optimizer',
        'train_records': len(train_rows), 'validation_records': len(validation_rows),
        'train_questions': len({r['question'] for r in train_rows}),
        'validation_questions': len({r['question'] for r in validation_rows}),
        'checkpoint_selection': 'lowest epoch-end validation raw PSI; test never loaded',
        'checkpoint_epochs': 'every epoch plus original rank-1 initialization',
        'test_caveat': 'Source evaluation questions were used in earlier exploratory SVD; no test data used in this training run',
        'device': args.device, 'gpu': torch.cuda.get_device_name(args.device),
        'torch': torch.__version__, 'transformers': transformers.__version__,
        'input_sha256': fingerprints, 'matched_reference': str(reference_path),
        'source_sha256': {str(path): sha(path) for path in source_paths}}
    write_json(args.output / 'run_config.json', run_config)
    history, step = [], 0

    def forward(row):
        inputs = batch(row, args.device)
        inputs['user_steering_coeffs'] = torch.ones(1, device=args.device)
        try:
            return forward_pass_prompt_steering_imitation(steered.intervened_model,
                batch(row, args.device, target=True), inputs, args.device, layers, loss_spec, steering_location='question_and_answer')
        finally:
            steered.intervened_model.remove_hooks()

    def evaluate(rows, label):
        module.eval()
        values = []
        per_question = {}
        with torch.no_grad():
            for row in rows:
                result = forward(row)
                value = result.loss.item()
                assert torch.isfinite(result.loss), f'Nonfinite {label} loss at {row["id"]}'
                values.append(value)
                per_question.setdefault(str(row['question_index']), []).append(value)
                del result
        return {'mean': sum(values) / len(values),
                'question_macro_mean': sum(sum(v)/len(v) for v in per_question.values()) / len(per_question),
                'per_question_mean': {q: sum(v)/len(v) for q, v in per_question.items()},
                'records': len(values)}

    def assert_frozen():
        assert all(not p.requires_grad and p.grad is None and p._version == base_versions[name]
                   for name, p in base.named_parameters())

    def save_checkpoint(epoch):
        path = args.output / f'checkpoint_epoch_{epoch:02d}'
        steered.save(str(path))
        torch.save({'completed_epochs': epoch, 'optimizer_steps': step, 'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(), 'torch_rng_state': torch.get_rng_state(),
                    'cuda_rng_state': torch.cuda.get_rng_state(args.device),
                    'shuffle_rng_state': shuffle.get_state(), 'history': history,
                    'run_config_sha256': sha(args.output / 'run_config.json'),
                    'smoke_test_only': False, 'fresh_initialization_run': True}, path / 'training_state.pt')
        return path

    initial_state = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    probe = forward(train_rows[0])
    smoke_before = probe.loss.item()
    gate_penalty = sum(o.regularization_loss for o in probe.intervention_outputs.values()
                       if o.regularization_loss is not None)
    smoke_objective = probe.loss + gate_penalty
    smoke_objective.backward()
    gradient_norms = {name: p.grad.norm().item() for name,p in module.named_parameters()}
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
    assert all(gradient_norms[f'{l}.steering_proj.weight'] > 0 for l in layers)
    assert any(gradient_norms[f'{l}.steering_location_fit_proj.weight'] > 0 for l in layers)
    optimizer.step()
    with torch.no_grad():
        smoke_after = forward(train_rows[0]).loss.item()
    steered.save(str(args.output / 'smoke_after_one_update'))
    smoke_saved = {}
    for l in layers:
        state = torch.load(args.output / f'smoke_after_one_update/intervention_layer_{l}/focused_steering_module_state_dict.pt', map_location=args.device, weights_only=True)
        smoke_saved.update({f'{l}.{k}': v for k,v in state.items()})
    assert all(torch.equal(t, smoke_saved[name]) for name,t in module.state_dict().items())
    assert any(not torch.equal(t, initial_state[name]) for name,t in module.state_dict().items())
    del probe, smoke_objective, gate_penalty, smoke_saved, optimizer, scheduler
    steered.intervened_model.remove_hooks()
    torch.manual_seed(args.seed)
    steered = FocusedSteeredModel(base, tokenizer, config)
    steered.to(args.device)
    module = torch.nn.ModuleDict({str(l): steered.layer_to_intervention[l][1] for l in layers})
    assert all(torch.equal(t, initial_state[name]) for name,t in module.state_dict().items())
    del initial_state
    parameters = list(module.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=1e-4)
    scheduler = get_scheduler('linear', optimizer=optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    assert not optimizer.state
    write_json(args.output / 'gpu_smoke.json', {'status': 'passed', 'sample_id': train_rows[0]['id'],
        'raw_psi_before': smoke_before, 'raw_psi_after_one_update': smoke_after,
        'gradient_norms': gradient_norms, 'saved_weights_match_live': True,
        'formal_weights_reinitialized_exact': True, 'formal_optimizer_empty': True})
    print(f'GPU SMOKE passed: PSI {smoke_before:.6f} -> {smoke_after:.6f}; formal weights reinitialized', flush=True)
    started = time.perf_counter()
    print('Computing fresh-initialization train and validation losses', flush=True)
    initial_train = evaluate(train_rows, 'initial train')
    initial_validation = evaluate(validation_rows, 'initial validation')
    history.append({'epoch': 0, 'optimizer_steps': 0, 'train_fixed': initial_train,
                    'validation': initial_validation, 'elapsed_seconds': time.perf_counter() - started})
    append_jsonl(args.output / 'metrics.jsonl', history[-1])
    save_checkpoint(0)
    print(f'INITIAL train={initial_train["mean"]:.6f} validation={initial_validation["mean"]:.6f}', flush=True)
    best_loss, best_epoch = float('inf'), None
    torch.cuda.reset_peak_memory_stats(args.device)
    for epoch in range(1, args.epochs + 1):
        module.train()
        order = torch.randperm(len(train_rows), generator=shuffle).tolist()
        losses = []
        penalties = []
        for batch_index, index in enumerate(order):
            row = train_rows[index]
            optimizer.zero_grad(set_to_none=True)
            result = forward(row)
            penalty = sum(o.regularization_loss for o in result.intervention_outputs.values()
                          if o.regularization_loss is not None)
            loss = result.loss + penalty
            assert torch.isfinite(loss), f'Nonfinite loss epoch={epoch} id={row["id"]}'
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters), 'Nonfinite gradient'
            value = result.loss.item()
            penalty_value = penalty.item()
            optimizer.step()
            scheduler.step()
            step += 1
            losses.append(value)
            penalties.append(penalty_value)
            del result, loss, penalty
            append_jsonl(args.output / 'steps.jsonl', {'step': step, 'epoch': epoch, 'id': row['id'],
                'raw_psi': value, 'gate_regularization': penalty_value, 'learning_rate_next_step': scheduler.get_last_lr()[0]})
            if (batch_index + 1) % 25 == 0 or batch_index + 1 == len(order):
                print(f'epoch={epoch}/{args.epochs} batch={batch_index+1}/{len(order)} '
                      f'step={step}/{total_steps} recent_loss={sum(losses[-25:])/len(losses[-25:]):.6f}', flush=True)
        optimizer.zero_grad(set_to_none=True)
        validation = evaluate(validation_rows, 'validation')
        assert_frozen()
        record = {'epoch': epoch, 'optimizer_steps': step, 'train_online_mean': sum(losses) / len(losses),
                  'gate_regularization_online_mean': sum(penalties)/len(penalties),
                  'validation': validation, 'learning_rate_next_step': scheduler.get_last_lr()[0],
                  'elapsed_seconds': time.perf_counter() - started}
        history.append(record)
        append_jsonl(args.output / 'metrics.jsonl', record)
        save_checkpoint(epoch)
        if validation['mean'] < best_loss:
            best_loss, best_epoch = validation['mean'], epoch
        print(f'EPOCH {epoch} train_online={record["train_online_mean"]:.6f} '
              f'validation={validation["mean"]:.6f} best_epoch={best_epoch}', flush=True)
    final_train = evaluate(train_rows, 'final train')
    assert_frozen()
    assert step == total_steps
    assert all(sha(Path(path)) == digest for path, digest in fingerprints.items())
    assert all(sha(path) == run_config['source_sha256'][str(path)] for path in source_paths)
    final_checkpoint = args.output / f'checkpoint_epoch_{args.epochs:02d}'
    for l in layers:
        saved = torch.load(final_checkpoint / f'intervention_layer_{l}/focused_steering_module_state_dict.pt', weights_only=True, map_location=args.device)
        assert all(torch.equal(t, saved[k]) for k,t in module[str(l)].state_dict().items())
    # A common response-only raw PSI for comparison with the archived single-layer runs.
    from dataclasses import replace
    qr_loss_spec = loss_spec
    loss_spec = replace(qr_loss_spec, loss_on_response_only=True)
    response_only_train = evaluate(train_rows, 'response-only final train')
    response_only_validation = evaluate(validation_rows, 'response-only final validation')
    loss_spec = qr_loss_spec
    with (args.output / 'metrics.csv').open('x', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['epoch', 'train_online_mean', 'validation_mean', 'validation_question_macro_mean'])
        for rec in history:
            writer.writerow([rec['epoch'], rec.get('train_online_mean', rec.get('train_fixed', {}).get('mean')),
                             rec['validation']['mean'], rec['validation']['question_macro_mean']])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r['epoch'] for r in history[1:]], [r['train_online_mean'] for r in history[1:]], label='Train (online mean)')
    ax.plot([r['epoch'] for r in history], [r['validation']['mean'] for r in history], label='Validation (fixed epoch model)')
    ax.set(xlabel='Epoch', ylabel='Raw PSI loss (sum over 28 layers)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / 'loss_curve.png', dpi=160)
    plt.close(fig)
    report = {'status': 'complete', 'epochs': args.epochs, 'optimizer_steps': step,
        'response_only_final_train': response_only_train, 'response_only_final_validation': response_only_validation,
        'initial_train_fixed': initial_train, 'final_train_fixed': final_train,
        'initial_validation': initial_validation, 'final_validation': history[-1]['validation'],
        'best_epoch': best_epoch, 'best_validation_mean': best_loss,
        'best_checkpoint': str(args.output / f'checkpoint_epoch_{best_epoch:02d}'),
        'final_checkpoint': str(final_checkpoint), 'device': args.device,
        'base_frozen_verified': True, 'final_checkpoint_matches_live_weights': True,
        'fresh_initialization': True, 'smoke_reinitialization_exact': True, 'test_loaded': False,
        'peak_gpu_allocated_GiB': torch.cuda.max_memory_allocated(args.device) / 1024**3,
        'elapsed_seconds': time.perf_counter() - started,
        'run_config_sha256': sha(args.output / 'run_config.json'),
        'artifact_sha256': {str(path.relative_to(args.output)): sha(path) for path in sorted(args.output.rglob('*'))
                           if path.is_file() and path.suffix not in ('.log',)}}
    write_json(args.output / 'report.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
