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


def fit_all_layers(base, rows, device, rank, instruction_ids=None, row_spans=False):
    import torch

    layers = base.model.layers
    grams = torch.zeros((len(layers), base.config.hidden_size, base.config.hidden_size),
                        dtype=torch.float64, device=device)

    def capture(ids, start):
        values = []
        def collect(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            values.append(hidden[0, start:].float())
        hooks = [layer.register_forward_hook(collect) for layer in layers]
        try:
            base.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        return values

    def local_pair(row):
        ids = row['x_prime_y_prime_token_ids']
        start = row['answer_start_prime']
        # Check that removing exactly the instruction span reproduces the archived empty prompt.
        empty, full = row['x_token_ids'], row['x_prime_token_ids']
        if row_spans:
            offset, end = row['instruction_span']
        else:
            offset = next(i for i, pair in enumerate(zip(empty, full)) if pair[0] != pair[1])
            end = offset + len(instruction_ids)
            assert full[offset:end] == instruction_ids
        assert offset < end and full[:offset] + full[end:] == empty
        n = len(ids)
        allowed = torch.ones(n, n, dtype=torch.bool, device=device).tril_()
        allowed[:, offset:end] = False
        mask = torch.zeros((1, 1, n, n), dtype=base.dtype, device=device)
        mask.masked_fill_(~allowed, float('-inf'))
        normal, masked = [], []

        def compare(layer, inputs, kwargs, output):
            # Calling forward directly avoids re-entering this hook. Return None so
            # subsequent blocks always receive the normal, full-prompt activation.
            blocked = mask
            if row_spans and kwargs['attention_mask'] is not None:
                blocked = kwargs['attention_mask'].clone()
                blocked[..., offset:end] = float('-inf')
            alternative = layer.forward(*inputs, **{**kwargs, 'attention_mask': blocked})
            if isinstance(output, tuple):
                output, alternative = output[0], alternative[0]
            normal.append(output[0, start:].float())
            masked.append(alternative[0, start:].float())

        hooks = [layer.register_forward_hook(compare, with_kwargs=True) for layer in layers]
        try:
            base.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        assert len(normal) == len(layers)
        return normal, masked

    with torch.inference_mode():
        for row in rows:
            if instruction_ids is None and not row_spans:
                baseline = capture(row['xy_prime_token_ids'], row['answer_start'])
                target = capture(row['x_prime_y_prime_token_ids'], row['answer_start_prime'])
            else:
                target, baseline = local_pair(row)
            for layer, (a, b) in enumerate(zip(target, baseline, strict=True)):
                delta = (a - b).double()
                assert delta.shape == (row['answer_length'], base.config.hidden_size)
                grams[layer].addmm_(delta.T, delta)
        bases = {}
        coverage = []
        for layer, gram in enumerate(grams):
            energy, vectors = torch.linalg.eigh(gram.cpu())
            basis = vectors[:, -rank:].flip([1]).float().contiguous()
            basis *= basis[basis.abs().argmax(dim=0), torch.arange(rank)].sign()
            assert torch.isfinite(energy).all() and energy[-rank] > 0
            coverage.append((energy[-rank:].sum() / energy.sum()).item())
            bases[layer] = basis
    return bases, coverage


def train_v256(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke-report', type=Path)
    parser.add_argument('--local-instruction-mask', action='store_true')
    parser.add_argument('--all-layer-v8', action='store_true')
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
    if not args.all_layer_v8:
        if args.smoke_report is None:
            parser.error('V256 requires --smoke-report')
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
    if not args.all_layer_v8:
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
    layers = list(range(28)) if args.all_layer_v8 else [15]
    rank = 8 if args.all_layer_v8 else 256
    if args.all_layer_v8:
        instruction_ids = None
        if args.local_instruction_mask:
            assert base.config._attn_implementation == 'sdpa'
            instruction_ids = tokenizer.encode(row0['trait_instruction'], add_special_tokens=False)
        bases, coverage = fit_all_layers(base, train_rows, args.device, rank, instruction_ids)
        torch.save({'instruction_mask_ids': instruction_ids, 'bases': bases, 'energy_fractions_top8': coverage,
                    'train_sha256': fingerprints[str(root / 'train.jsonl')],
                    'train_ids': [row['id'] for row in train_rows]}, args.output / 'bases.pt')
    else:
        bases = artifact['basis']
    config = SVDSubspaceConfig(layers=layers, device=args.device, steering_location='answer_only',
                               rank=rank, coefficient_hidden_size=256)
    steered = SVDSubspaceSteeredModel(base, tokenizer, config, bases)
    steered.to(args.device)
    modules = torch.nn.ModuleList([steered.layer_to_intervention[i][1] for i in layers])
    frozen_bases = [m.basis.clone() for m in modules]
    assert all(torch.count_nonzero(p) == 0 for m in modules for p in m.coefficients[-1].parameters())
    parameters = list(modules.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=1e-4)
    total_steps = args.epochs * len(train_rows)
    scheduler = get_scheduler('linear', optimizer=optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    shuffle = torch.Generator().manual_seed(args.seed)
    loss_spec = LossSpecification(objective='prompt_steering_imitation', layers_to_imitate='all',
                                  loss_on_response_only=True, normalize_psi_loss=False)
    run_config = {'model': row0['model'], 'revision': row0['model_revision'], 'snapshot': snapshot,
        'trait': selection['trait'], 'instruction': row0['trait_instruction'], 'layers_to_steer': layers,
        'loss_specification': asdict(loss_spec), 'loss_aggregation': 'sum MSE over 28 decoder outputs, mean over aligned tokens and examples',
        'boundary': 'legacy answer_only: last prompt token plus answer tokens; original stored IDs, no retokenization or added EOS',
        'rank': rank, 'coefficient_hidden_size': 256, 'trainable_parameters': sum(p.numel() for p in parameters),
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
        'gpu_smoke_report_sha256': sha(args.smoke_report) if args.smoke_report else None,
        'source_sha256': {str(path): sha(path) for path in source_paths}}
    if args.local_instruction_mask:
        run_config['basis_method'] = 'full prompt minus same block with instruction KV columns masked; preceding blocks see full prompt'
        run_config['masked_instruction_token_ids'] = instruction_ids
    write_json(args.output / 'run_config.json', run_config)
    history, step = [], 0

    def forward(row):
        inputs = batch(row, args.device)
        inputs['user_steering_coeffs'] = torch.ones(1, device=args.device)
        try:
            return forward_pass_prompt_steering_imitation(steered.intervened_model,
                batch(row, args.device, target=True), inputs, args.device, layers, loss_spec)
        finally:
            steered.intervened_model.remove_hooks()

    def evaluate(rows, label):
        modules.eval()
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
        assert all(torch.equal(m.basis, b) and m.basis.grad is None for m, b in zip(modules, frozen_bases))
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
        modules.train()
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
    for layer, module, frozen_basis in zip(layers, modules, frozen_bases):
        saved = torch.load(final_checkpoint / f'intervention_layer_{layer}/svd_subspace_state_dict.pt',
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
    'v8-all-local-mask': 'train_persona_svd_subspace.py',
    'v8-all': 'train_persona_svd_subspace.py',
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


def ifeval_comparison(argv):
    """Matched Gemma format experiment on the bundled evaluated train and test prompts."""
    import hashlib
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler
    from ase.steering.focused_steering import FocusedSteeredModel, FocusedSteeredModelConfig
    from ase.steering.svd_subspace_steering import SVDSubspaceSteeredModel, SVDSubspaceConfig
    from ase.steering.steering_base import LossSpecification, forward_pass_prompt_steering_imitation
    from smoke_persona_svd_subspace import batch

    parser = argparse.ArgumentParser(description=ifeval_comparison.__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--instruction', required=True, choices=['change_case:english_lowercase', 'startend:quotation', 'detectable_format:json_format'])
    parser.add_argument('--method', required=True, choices=['original', 'local_mask', 'apsr', 'baselines'])
    parser.add_argument('--device', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    device, out = args.device, args.output
    torch.cuda.set_device(device)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(args.snapshot, dtype=torch.bfloat16, attn_implementation='eager', local_files_only=True).to(device).eval()
    base.requires_grad_(False)
    layers = list(range(base.config.num_hidden_layers))
    data = Path('llm_steer_instruct_data')
    train_file = data/'gemma-2-2b-it_llm_steer_augmented_format_instructions_evaluated.jsonl'
    test_file = data/'baseline_outputs/gemma-2-2b-it/standard/out.jsonl'
    test_all = read(test_file)
    test = [r for r in test_all if r['instruction_id_list_for_eval'] == [args.instruction]]

    def ids(prompt):
        return tok.apply_chat_template([{'role':'user', 'content':prompt}], tokenize=True, add_generation_prompt=True)

    def identity(question):
        return ' '.join(question.split()).casefold()

    forbidden = {identity(r['prompt_without_instruction']) for r in test_all if r['instruction_id_list_for_eval']==[args.instruction]}
    candidates = {}
    for r in read(train_file):
        if r['single_instruction_id'] != args.instruction or not r['follow_all_instructions'] or r['coherence'] < 50:
            continue
        q = r['prompt_without_instruction']
        key = identity(q)
        if key in forbidden or not r['prompt'].startswith(q) or key in candidates:
            continue
        x, full = ids(q), ids(r['prompt'])
        a = next((i for i,(u,v) in enumerate(zip(x, full)) if u != v), len(x))
        b = a + len(full) - len(x)
        if b <= a or full[:a] + full[b:] != x:
            continue
        if tok.decode(full[a:b]).strip() != r['prompt'][len(q):].strip():
            continue
        answer = tok.encode(r['response'], add_special_tokens=False)
        if not answer or len(full)+len(answer)>768:
            continue
        candidates[key] = dict(id=r['Index'],question=q,x_token_ids=x,x_prime_token_ids=full,
            xy_prime_token_ids=x+answer,x_prime_y_prime_token_ids=full+answer,answer_length=len(answer),
            instruction_span=[a,b],answer_start=len(x),answer_start_prime=len(full),
            last_input_token_index=len(x)-1,last_input_token_index_prime=len(full)-1,
            last_system_token_index=0,last_system_token_index_prime=0)
    ordered = [candidates[k] for k in sorted(candidates,key=lambda s:hashlib.sha256(('123:'+s).encode()).digest())]
    assert len(ordered)>=76, (args.instruction,len(ordered))
    train, valid = ordered[:64], ordered[64:76]
    out.mkdir(parents=True,exist_ok=False)
    config = dict(instruction=args.instruction,method=args.method,model='google/gemma-2-2b-it',snapshot=str(args.snapshot),
        train_ids=[r['id'] for r in train],validation_ids=[r['id'] for r in valid],test_keys=[r['key'] for r in test],
        eligible_unique=len(ordered),train_sha256=sha(train_file),test_source_sha256=sha(test_file),
        script_sha256=sha(Path(__file__)),layers=layers,seed=123,epochs=15,alpha=1.0,lr=1e-4,
        weight_decay=1e-4,batch_size=1,max_train_tokens=768,max_new_tokens=2048,decoding='greedy',
        objective='all-layer raw response-only PSI',device=device,torch=str(torch.__version__))
    write_json(out/'config.json',config)
    wrapper = None
    if args.method!='baselines':
        torch.manual_seed(123)
        if args.method=='apsr':
            cfg = FocusedSteeredModelConfig(layers=layers,device=device,steering_location='answer_only',
                use_steering_coeff_bias=False,regularization_coefficient=None)
            wrapper = FocusedSteeredModel(base,tok,cfg)
        else:
            bases,energy = fit_all_layers(base,train,device,8,row_spans=args.method=='local_mask')
            torch.save(dict(bases=bases,energy=energy),out/'bases.pt')
            cfg = SVDSubspaceConfig(layers=layers,device=device,steering_location='answer_only',rank=8,coefficient_hidden_size=256)
            wrapper = SVDSubspaceSteeredModel(base,tok,cfg,bases)
        wrapper.to(device)
        params = [p for _,m in wrapper.layer_to_intervention.values() for p in m.parameters() if p.requires_grad]
        optim = torch.optim.AdamW(params,lr=1e-4,weight_decay=1e-4)
        scheduler = get_scheduler('linear',optimizer=optim,num_warmup_steps=0,num_training_steps=15*len(train))
        shuffle = torch.Generator().manual_seed(123)
        spec = LossSpecification(objective='prompt_steering_imitation',layers_to_imitate='all',loss_on_response_only=True)
        base.config.use_cache=False

        def loss(r):
            inputs=batch(r,device)
            inputs['user_steering_coeffs']=torch.ones(1,device=device)
            try:
                return forward_pass_prompt_steering_imitation(wrapper.intervened_model,batch(r,device,target=True),inputs,device,layers,spec).loss
            finally:
                wrapper.intervened_model.remove_hooks()
        for epoch in range(1,16):
            for i in torch.randperm(len(train),generator=shuffle).tolist():
                optim.zero_grad(set_to_none=True)
                value = loss(train[i])
                assert torch.isfinite(value), train[i]['id']
                value.backward()
                optim.step()
                scheduler.step()
            with torch.no_grad():
                psi=sum(loss(r).item() for r in valid)/len(valid)
            assert 0<=psi<float('inf')
            append_jsonl(out/'metrics.jsonl',dict(epoch=epoch,validation_psi=psi))
            print(epoch,psi,flush=True)
        wrapper.save(str(out/'checkpoint_epoch_15'))
        write_json(out/'training.json',dict(steps=15*len(train),parameters=sum(p.numel() for p in params),validation_psi=psi))
    base.config.use_cache=True
    gen=dict(max_new_tokens=2048,do_sample=False,use_cache=True)
    with torch.inference_mode():
        for method in (['no_instruction','text_instruction'] if wrapper is None else [args.method]):
            for r in test:
                x=ids(r['prompt'] if method=='text_instruction' else r['prompt_without_instruction'])
                inp=torch.tensor([x],device=device)
                inputs=dict(input_ids=inp,attention_mask=torch.ones_like(inp))
                if wrapper is None:
                    result=base.generate(**inputs,**gen)
                else:
                    result=wrapper.intervened_model.generate(inputs,torch.tensor([0],device=device),
                        torch.tensor([len(x)-1],device=device),torch.ones(1,device=device),gen)
                tokens=result[0,len(x):].tolist()
                append_jsonl(out/'responses.jsonl',dict(method=method,key=r['key'],prompt=r['prompt'],question=r['prompt_without_instruction'],
                    kwargs=r['kwargs'],instruction=args.instruction,tokens=tokens,response=tok.decode(tokens,skip_special_tokens=True)))
    print('complete',flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['ifeval']:
        return ifeval_comparison(argv[1:])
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
        if method in ('v8-all', 'v8-all-local-mask'):
            command.append('--all-layer-v8')
            if method == 'v8-all-local-mask':
                command.append('--local-instruction-mask')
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
