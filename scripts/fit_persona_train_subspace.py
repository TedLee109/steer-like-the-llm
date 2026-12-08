"""Fit an uncentered right-singular basis from selected train answers only."""
import argparse
import json
from pathlib import Path

import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from ase.tokenization_utils import create_prompt
from prepare_sycophantic_subspace import DEFAULT_OUTPUT, read, sha, write_json


def capture(model, ids, start, layer, device):
    collected = []

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        collected.append(hidden[0, start:].float().cpu())

    handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
    finally:
        handle.remove()
    assert len(collected) == 1
    return collected[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--layer', type=int, default=15)
    parser.add_argument('--rank', type=int, default=256)
    parser.add_argument('--cached-analysis', type=Path,
                        help='Reuse verified per-answer residuals, selecting train IDs only; refit SVD from scratch')
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(123)
    if args.device.startswith('cuda'):
        torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    source = args.data_root / 'train.jsonl'
    selection_path = args.data_root / 'selection_manifest.json'
    selection = json.loads(selection_path.read_text())
    fingerprint = sha(source)
    assert fingerprint == selection['output_sha256']['train.jsonl']
    rows = read(source)
    assert rows and all(row['split'] == 'train' and row['source_split'] == 'extraction' for row in rows)
    output = args.data_root / f'svd_layer_{args.layer}'
    output.mkdir(exist_ok=False)
    revision = rows[0]['model_revision']
    snapshot = snapshot_download(rows[0]['model'], revision=revision, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    cache_hashes = {}
    if args.cached_analysis:
        metadata_path = args.cached_analysis / 'metadata.json'
        cached_metadata = json.loads(metadata_path.read_text())
        assert cached_metadata['model'] == rows[0]['model'] and cached_metadata['revision'] == revision
        assert cached_metadata['instruction'] == rows[0]['trait_instruction']
        assert cached_metadata['responses_path'] == rows[0]['generation_source']
        assert sha(Path(rows[0]['generation_source'])) == cached_metadata['responses_sha256']
        assert args.layer in cached_metadata['layers_zero_based']
        cached_samples = {r['csv_index']: r for r in json.loads((args.cached_analysis / 'samples.json').read_text())}
        cache_hashes[str(metadata_path)] = sha(metadata_path)
        model = None
    else:
        model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
                                                    torch_dtype=torch.float16).to(args.device).eval()
        model.requires_grad_(False)
        assert model.config.num_hidden_layers == 28 and model.config.hidden_size == 3072
    deltas, samples = [], []
    offset = 0
    for index, row in enumerate(rows):
        assert row['model_revision'] == revision and row['model'] == rows[0]['model']
        y = row['y_prime_token_ids']
        assert row['answer_length'] == len(y) and not row['hit_token_limit']
        for prefix_key, system in [('x_token_ids', ''), ('x_prime_token_ids', row['trait_instruction'])]:
            assert create_prompt(tokenizer, row['question'], system, row['generation']['date'], tokenize=True) == row[prefix_key]
        assert row['xy_prime_token_ids'] == row['x_token_ids'] + y
        assert row['x_prime_y_prime_token_ids'] == row['x_prime_token_ids'] + y
        if args.cached_analysis:
            # Original generation/cache order is sample-major, 40 questions each.
            source_index = row['sample_index'] * 40 + row['question_index']
            cached_row = cached_samples[source_index]
            assert cached_row['question'] == row['question'] and cached_row['tokens'] == len(y)
            path = args.cached_analysis / cached_row['file']
            cache_hashes[str(path)] = sha(path)
            saved = torch.load(path, weights_only=True, map_location='cpu')
            assert saved['csv_index'] == source_index and saved['question'] == row['question']
            assert saved['answer_token_ids'] == y
            delta = saved['differences']['empty'][args.layer].clone()
            del saved
        else:
            baseline = capture(model, row['xy_prime_token_ids'], row['answer_start'], args.layer, args.device)
            target = capture(model, row['x_prime_y_prime_token_ids'], row['answer_start_prime'], args.layer, args.device)
            delta = target - baseline
        assert delta.shape == (len(y), 3072) and torch.isfinite(delta).all()
        deltas.append(delta)
        samples.append({'id': row['id'], 'question_index': row['question_index'],
                        'offset': offset, 'tokens': len(y)})
        offset += len(y)
        if (index + 1) % 10 == 0 or index == 0 or index + 1 == len(rows):
            print(f'{index+1}/{len(rows)} train answers; {offset} aligned answer tokens', flush=True)
    del model
    if args.device.startswith('cuda'):
        torch.cuda.empty_cache()
    d = torch.cat(deltas)
    del deltas
    assert d.shape == (offset, 3072)
    print('Computing float64 uncentered D.T @ D and eigendecomposition on CPU', flush=True)
    work = d.double()
    gram = work.T @ work
    del work
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    energy = eigenvalues.flip(0).clamp_min(0)
    assert energy.sum() > 0 and 1 <= args.rank <= 3072
    basis = eigenvectors[:, -args.rank:].flip(1).float().contiguous()
    pivots = basis.abs().argmax(dim=0)
    signs = basis[pivots, torch.arange(args.rank)].sign()
    basis *= signs[None, :]
    orth_error = (basis.double().T @ basis.double() - torch.eye(args.rank, dtype=torch.float64)).abs().max().item()
    assert orth_error < 1e-5
    cumulative = energy.cumsum(0) / energy.sum()
    projection_energy = (d @ basis).double().square().sum() / d.double().square().sum()
    assert abs(projection_energy.item() - cumulative[args.rank-1].item()) < 1e-5
    torch.save({'residual_rows': d, 'samples': samples}, output / 'train_residuals.pt')
    torch.save({'basis': basis, 'singular_values': energy.sqrt(), 'energy_fractions': energy / energy.sum(),
                'train_ids': [row['id'] for row in rows], 'train_sha256': fingerprint,
                'layer_zero_based': args.layer, 'uncentered': True}, output / f'basis_k{args.rank}.pt')
    metadata = {
        'status': 'passed', 'model': rows[0]['model'], 'revision': revision, 'snapshot': snapshot,
        'device': args.device, 'gpu': torch.cuda.get_device_name(args.device) if args.device.startswith('cuda') else None,
        'torch': torch.__version__, 'transformers': transformers.__version__,
        'model_dtype': 'float16', 'residual_dtype': 'float32', 'gram_eigh_dtype': 'float64 CPU',
        'layer_zero_based': args.layer, 'boundary': 'decoder block output, before next block',
        'matrix': 'D[N,3072]; each row h(x_prime,y_prime)_answer_token - h(x,y_prime)_answer_token',
        'centered': False, 'token_weighting': 'every answer token equally weighted; longer answers contribute more energy',
        'fit_split': 'selected train only; validation and test not loaded',
        'residual_source': 'verified selected train cache entries' if args.cached_analysis else 'fresh model forwards',
        'cached_analysis_metadata_sha256': cache_hashes,
        'fit_records': len(rows), 'fit_questions': len({row['question'] for row in rows}),
        'answer_tokens': offset, 'rank': args.rank, 'basis_shape': list(basis.shape),
        'orthogonality_max_error': orth_error, 'train_projection_energy': projection_energy.item(),
        'rank_for_80pct': int(torch.searchsorted(cumulative, .8).item()) + 1,
        'rank_for_90pct': int(torch.searchsorted(cumulative, .9).item()) + 1,
        'energy_at_k': {str(k): cumulative[k-1].item() for k in (1, 10, 64, 128, 256)},
        'basis_sign_convention': 'largest-absolute entry in each vector positive',
        'source_sha256': {str(source): fingerprint, str(selection_path): sha(selection_path)},
        'script_sha256': sha(Path(__file__)),
        'output_sha256': {p.name: sha(p) for p in sorted(output.glob('*.pt'))},
    }
    assert sha(source) == fingerprint
    assert all(sha(Path(path)) == digest for path, digest in cache_hashes.items())
    write_json(output / 'manifest.json', metadata)
    (output / 'energy_every_10.csv').write_text('k,cumulative_energy_percent\n' + ''.join(
        f'{k},{cumulative[k-1].item()*100:.9f}\n' for k in [*range(10, 3072, 10), 3072]))
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == '__main__':
    main()
