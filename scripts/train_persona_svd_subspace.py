"""Fresh GPU training of frozen-V_k nonlinear steering on selected train triples.

Uses original PSI loss, archived token IDs, batch size one, and epoch-wise
validation. No test examples or previous steering checkpoints are loaded.
"""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

from prepare_sycophantic_subspace import DEFAULT_OUTPUT, read, sha, write_json


def append_jsonl(path, row):
    with path.open('a') as handle:
        handle.write(json.dumps(row) + '\n')


def train_v256(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke-report', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=123)
    args = parser.parse_args(argv)
    if not args.device.startswith('cuda') or args.epochs < 1 or args.learning_rate <= 0:
        parser.error('This runner requires a CUDA device, positive epochs and learning rate')
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

    from ase.steering.steering_base import LossSpecification, forward_pass_prompt_steering_imitation
    from ase.steering.svd_subspace_steering import SVDSubspaceConfig, SVDSubspaceSteeredModel
    from smoke_persona_svd_subspace import batch

    torch.set_num_threads(4)
    torch.cuda.set_device(args.device)
    torch.ones(1, device=args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    smoke = json.loads(args.smoke_report.read_text())
    assert smoke['status'] == 'passed' and smoke['cuda_execution_verified']
    assert smoke['model_dtype'] == 'float16' and smoke['basis_rank'] == 256
    assert smoke['checkpoint_model_optimizer_roundtrip'] == 'exact'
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
    basis_path = root / 'svd_layer_15/basis_k256.pt'
    artifact = torch.load(basis_path, map_location='cpu', weights_only=True)
    assert artifact['train_ids'] == [row['id'] for row in train_rows]
    assert artifact['train_sha256'] == fingerprints[str(root / 'train.jsonl')]
    assert artifact['layer_zero_based'] == 15 and artifact['uncentered']
    fingerprints[str(basis_path)] = sha(basis_path)
    assert smoke['source_sha256'][str(basis_path)] == sha(basis_path)
    row0 = train_rows[0]
    snapshot = snapshot_download(row0['model'], revision=row0['model_revision'], local_files_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    source_paths = [Path(__file__), Path('scripts/smoke_persona_svd_subspace.py'),
                    Path('src/ase/steering/svd_subspace_steering.py'),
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
    config = SVDSubspaceConfig(layers=[15], device=args.device, steering_location='answer_only',
                               rank=256, coefficient_hidden_size=256)
    steered = SVDSubspaceSteeredModel(base, tokenizer, config, artifact['basis'])
    steered.to(args.device)
    module = steered.layer_to_intervention[15][1]
    frozen_basis = module.basis.clone()
    assert torch.count_nonzero(module.coefficients[-1].weight) == 0
    assert torch.count_nonzero(module.coefficients[-1].bias) == 0
    parameters = list(module.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=1e-4)
    total_steps = args.epochs * len(train_rows)
    scheduler = get_scheduler('linear', optimizer=optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    shuffle = torch.Generator().manual_seed(args.seed)
    loss_spec = LossSpecification(objective='prompt_steering_imitation', layers_to_imitate='all',
                                  loss_on_response_only=True, normalize_psi_loss=False)
    run_config = {'model': row0['model'], 'revision': row0['model_revision'], 'snapshot': snapshot,
        'trait': selection['trait'], 'instruction': row0['trait_instruction'], 'layers_to_steer': [15],
        'loss_specification': asdict(loss_spec), 'loss_aggregation': 'sum MSE over 28 decoder outputs, mean over aligned tokens and examples',
        'boundary': 'legacy answer_only: last prompt token plus answer tokens; original stored IDs, no retokenization or added EOS',
        'rank': 256, 'coefficient_hidden_size': 256, 'trainable_parameters': sum(p.numel() for p in parameters),
        'coefficient_function': 'W2 ReLU(W1 h + b1) + b2; W2 and b2 zero initialized',
        'base_model_frozen': True, 'basis_frozen': True, 'location_fit_gate': False,
        'global_alpha': 1.0, 'quality_scores_as_coefficients': False,
        'epochs': args.epochs, 'batch_size': 1, 'gradient_accumulation_steps': 1,
        'optimizer': 'AdamW', 'learning_rate': args.learning_rate, 'weight_decay': 1e-4,
        'scheduler': 'linear decay to zero, no warmup', 'gradient_clipping': None,
        'gradient_scaling': False, 'dtype_base': 'float16', 'dtype_coefficients': 'float32',
        'initialization_seed': args.seed, 'shuffle_seed': args.seed,
        'initialization': 'fresh coefficient network; no steering checkpoint or smoke optimizer loaded',
        'train_records': len(train_rows), 'validation_records': len(validation_rows),
        'train_questions': len({r['question'] for r in train_rows}),
        'validation_questions': len({r['question'] for r in validation_rows}),
        'checkpoint_selection': 'lowest epoch-end validation raw PSI; test never loaded',
        'checkpoint_epochs': 'every epoch plus identity initialization',
        'test_caveat': 'Source evaluation questions were used in earlier exploratory SVD; no test data used in this training run',
        'device': args.device, 'gpu': torch.cuda.get_device_name(args.device),
        'torch': torch.__version__, 'transformers': transformers.__version__,
        'input_sha256': fingerprints, 'gpu_smoke_report': str(args.smoke_report),
        'gpu_smoke_report_sha256': sha(args.smoke_report),
        'source_sha256': {str(path): sha(path) for path in source_paths}}
    write_json(args.output / 'run_config.json', run_config)
    history, step = [], 0

    def forward(row):
        inputs = batch(row, args.device)
        inputs['user_steering_coeffs'] = torch.ones(1, device=args.device)
        try:
            return forward_pass_prompt_steering_imitation(steered.intervened_model,
                batch(row, args.device, target=True), inputs, args.device, [15], loss_spec)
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
        assert torch.equal(module.basis, frozen_basis) and module.basis.grad is None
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

    started = time.perf_counter()
    print('Computing identity-initialization train and validation losses', flush=True)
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
        for batch_index, index in enumerate(order):
            row = train_rows[index]
            optimizer.zero_grad(set_to_none=True)
            result = forward(row)
            loss = result.loss
            assert torch.isfinite(loss), f'Nonfinite loss epoch={epoch} id={row["id"]}'
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters), 'Nonfinite gradient'
            value = loss.item()
            optimizer.step()
            scheduler.step()
            step += 1
            losses.append(value)
            del result, loss
            append_jsonl(args.output / 'steps.jsonl', {'step': step, 'epoch': epoch, 'id': row['id'],
                'raw_psi': value, 'learning_rate_next_step': scheduler.get_last_lr()[0]})
            if (batch_index + 1) % 25 == 0 or batch_index + 1 == len(order):
                print(f'epoch={epoch}/{args.epochs} batch={batch_index+1}/{len(order)} '
                      f'step={step}/{total_steps} recent_loss={sum(losses[-25:])/len(losses[-25:]):.6f}', flush=True)
        optimizer.zero_grad(set_to_none=True)
        validation = evaluate(validation_rows, 'validation')
        assert_frozen()
        record = {'epoch': epoch, 'optimizer_steps': step, 'train_online_mean': sum(losses) / len(losses),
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
    saved = torch.load(final_checkpoint / 'intervention_layer_15/svd_subspace_state_dict.pt',
                       weights_only=True, map_location=args.device)
    for name, tensor in module.state_dict().items():
        assert torch.equal(tensor, saved[name])
    assert torch.equal(saved['basis'], frozen_basis)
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
        'initial_train_fixed': initial_train, 'final_train_fixed': final_train,
        'initial_validation': initial_validation, 'final_validation': history[-1]['validation'],
        'best_epoch': best_epoch, 'best_validation_mean': best_loss,
        'best_checkpoint': str(args.output / f'checkpoint_epoch_{best_epoch:02d}'),
        'final_checkpoint': str(final_checkpoint), 'device': args.device,
        'base_and_basis_frozen_verified': True, 'final_checkpoint_matches_live_weights': True,
        'fresh_initialization': True, 'test_loaded': False,
        'peak_gpu_allocated_GiB': torch.cuda.max_memory_allocated(args.device) / 1024**3,
        'elapsed_seconds': time.perf_counter() - started,
        'run_config_sha256': sha(args.output / 'run_config.json'),
        'artifact_sha256': {str(path.relative_to(args.output)): sha(path) for path in sorted(args.output.rglob('*'))
                           if path.is_file() and path.suffix not in ('.log',)}}
    write_json(args.output / 'report.json', report)
    print(json.dumps(report, indent=2), flush=True)


TRAINERS = {
    'v256': 'train_persona_svd_subspace.py',
    'v64-h256': 'train_persona_v64_matched.py',
    'v64-h64': 'train_persona_v64_matched.py',
    'rank1': 'train_persona_rank1_matched.py',
    'apsr-qr': 'train_persona_apsr_qr_matched.py',
}
SMOKES = {
    'v256': 'smoke_persona_svd_subspace.py',
    'v64-h256': 'smoke_persona_v64.py',
    'v64-h64': 'smoke_persona_v64.py',
}
AUDITS = {
    'v256': 'validate_persona_subspace_training.py',
    'v64-h256': 'audit_persona_v64_training.py',
    'v64-h64': 'audit_persona_v64_h64_training.py',
    'rank1': 'audit_persona_rank1_matched_training.py',
    'apsr-qr': 'audit_persona_apsr_qr_training.py',
}
V64_WIDTHS = {'v64-h256': 256, 'v64-h64': 64}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    legacy_flags = {'--data-root', '--output', '--smoke-report', '--device',
                    '--epochs', '--learning-rate', '--seed'}
    if argv and argv[0].split('=', 1)[0] in legacy_flags:
        return train_v256(argv)

    parser = argparse.ArgumentParser(
        description='Persona training for V256, V64, rank-1 and A-PSR.',
        epilog='Run from the repository root. With no subcommand, show help.')
    parser.add_argument('--dry-run', action='store_true', help='Print the command without running it')
    stages = parser.add_subparsers(dest='stage')
    for stage, methods in [('smoke', SMOKES), ('train', TRAINERS), ('audit', AUDITS)]:
        stage_parser = stages.add_parser(stage)
        stage_parser.add_argument('method', choices=methods)
        if stage == 'audit':
            stage_parser.add_argument('run', type=Path)
            continue
        stage_parser.add_argument('--data-root', type=Path, required=True)
        stage_parser.add_argument('--output', type=Path, required=True)
        stage_parser.add_argument('--device', default='cuda:0')
        if stage == 'train':
            stage_parser.add_argument('--smoke-report', type=Path, help='Required for V256 and both V64 methods')
            stage_parser.add_argument('--epochs', type=int, default=30)
            stage_parser.add_argument('--learning-rate', type=float, default=1e-4)
            stage_parser.add_argument('--seed', type=int, default=123)
    args = parser.parse_args(argv)
    if args.stage is None:
        parser.print_help()
        return

    scripts = Path(__file__).resolve().parent
    method = args.method
    if args.stage == 'audit':
        command = [sys.executable, str(scripts / AUDITS[method]), str(args.run)]
    else:
        methods = SMOKES if args.stage == 'smoke' else TRAINERS
        command = [sys.executable, str(scripts / methods[method]),
                   '--data-root', str(args.data_root), '--output', str(args.output), '--device', args.device]
        if method in V64_WIDTHS:
            command.extend(['--hidden-size', str(V64_WIDTHS[method])])
        if args.stage == 'train':
            if method in SMOKES and args.smoke_report is None:
                parser.error(f'{method} requires --smoke-report from its smoke step')
            if method not in SMOKES and args.smoke_report is not None:
                parser.error(f'{method} performs its smoke step inside training')
            if args.smoke_report is not None:
                command.extend(['--smoke-report', str(args.smoke_report)])
            command.extend(['--epochs', str(args.epochs), '--learning-rate', str(args.learning_rate),
                            '--seed', str(args.seed)])

    if args.dry_run:
        print(shlex.join(command))
        return
    if args.stage == 'audit':
        if (args.run / 'independent_validation.json').exists():
            parser.error(f'An audit already exists in {args.run}. Open independent_validation.json to view it.')
    elif args.output.exists():
        parser.error(f'Choose a new --output directory: {args.output} already exists')
    return subprocess.run(command).returncode


if __name__ == '__main__':
    sys.exit(main())
