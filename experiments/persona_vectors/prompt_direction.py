"""Measure fixed-instruction activation differences; no steering training.

python -m experiments.persona_vectors.prompt_direction
Outputs are created exclusively; existing runs are never overwritten.
"""
import hashlib
import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from ase.data.data_config import DATA_DIR
from ase.data.persona_vectors import load_and_tokenize_persona_extraction_dataset_for_trait
from ase.tokenization_utils import create_prompt, create_prompt_and_answer


def spectrum(x, test=None, test_groups=None, device=None):
    """Best linear subspace through zero; allow signed token coefficients."""
    if device is None:
        gram = x.T @ x
    else:
        # Only the sufficient statistic returns to CPU for eigendecomposition.
        # Disable TF32 to avoid coarse Gram estimates affecting the spectrum.
        torch.backends.cuda.matmul.allow_tf32 = False
        work = x.to(device)
        gram = (work.T @ work).cpu()
        del work
    eigenvalues, vectors = torch.linalg.eigh(gram)
    energy = eigenvalues.clamp_min(0).flip(0)
    fractions = energy / energy.sum()
    direction = vectors[:, -1]
    if torch.dot(direction, x.mean(0)) < 0:
        direction = -direction
    cos = (x @ direction) / x.norm(dim=1).clamp_min(1e-12)
    out = {'rank1_energy': fractions[0].item(), 'rank2_energy': fractions[:2].sum().item(),
           'rank5_energy': fractions[:5].sum().item(),
           'rank_for_90pct': int(torch.searchsorted(fractions.cumsum(0), 0.9).item()) + 1,
           'effective_rank_participation': (energy.sum().square() / energy.square().sum()).item(),
           'cosine_quantiles': torch.quantile(cos, torch.tensor([0., .1, .5, .9, 1.])).tolist(),
           'positive_projection_fraction': (cos > 0).float().mean().item(),
           'energy_spectrum': fractions.tolist()}
    if test is not None:
        out['heldout_rank1_energy'] = ((test @ direction).square().sum() / test.square().sum()).item()
        out['heldout_rank2_energy'] = ((test @ vectors[:, -2:]).square().sum() / test.square().sum()).item()
    if test_groups is not None:
        numerators = torch.tensor([(a @ direction).square().sum().item() for a in test_groups], dtype=torch.float64)
        denominators = torch.tensor([a.square().sum().item() for a in test_groups], dtype=torch.float64)
        indices = torch.randint(len(test_groups), (2000, len(test_groups)),
                                generator=torch.Generator().manual_seed(123))
        bootstrap = numerators[indices].sum(1) / denominators[indices].sum(1)
        out['heldout_question_bootstrap_95pct'] = torch.quantile(bootstrap, torch.tensor([.025, .975], dtype=torch.float64)).tolist()
        out['heldout_per_question_rank1_energy'] = (numerators / denominators).tolist()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--responses', type=str, help='JSONL with question, answer, and fixed instruction')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, help='New output directory; existing directories are rejected')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.cuda.set_device(args.device)
    torch.ones(1, device=args.device)
    torch.manual_seed(123)
    model_name = 'meta-llama/Llama-3.2-3B-Instruct'
    revision = '0cb88a4f764b7a12671c53f0838cd831a0843b95'
    layers = [13, 14, 15]
    out = args.output or DATA_DIR / 'experiments/persona_prompt_direction' / datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    from huggingface_hub import snapshot_download
    snapshot = snapshot_download(model_name, revision=revision, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if args.responses:
        import pandas as pd
        pos = pd.read_json(args.responses, lines=True)
        assert len(pos) >= 500
        instruction_counts = pos.trait_instruction.value_counts().to_dict()
        traits = {str(value).split('_q')[0] for value in pos.id} if 'id' in pos else {'unknown'}
        assert len(traits) == 1
        trait = traits.pop()
    else:
        pos, _ = load_and_tokenize_persona_extraction_dataset_for_trait(
            'sycophantic', 'helpful', model_name, tokenizer, date_string='20 Oct 2025')
        assert len(pos) == 44
        counts = pos.trait_instruction.value_counts(sort=False)
        instruction = next(s for s in pos.trait_instruction.unique() if counts[s] == counts.max())
        instruction_counts = {s: int(n) for s, n in counts.items()}
        pos = pos[pos.trait_instruction == instruction].copy()
        trait = 'sycophantic'
    assert pos.trait_instruction.nunique() == 1
    questions = sorted(pos.question.unique())
    order = torch.randperm(len(questions), generator=torch.Generator().manual_seed(123)).tolist()
    train_questions = {questions[i] for i in order[:math.floor(len(questions) * .75)]}
    metadata = {'model': model_name, 'revision': revision, 'trait': trait, 'layers_zero_based': layers,
                'boundary': 'decoder block output residual stream, before next block',
                'instruction': pos.trait_instruction.iloc[0], 'rows': len(pos),
                'source_instruction_counts': instruction_counts,
                'selection': 'external unscored generations' if args.responses else 'first instruction in CSV order with maximal retained sample count',
                'responses_path': args.responses,
                'responses_sha256': hashlib.sha256(__import__('pathlib').Path(args.responses).read_bytes()).hexdigest() if args.responses else None,
                'analysis_script_sha256': hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),
                'unique_questions': len(questions), 'split_seed': 123,
                'train_questions': sorted(train_questions),
                'test_questions': sorted(set(questions) - train_questions),
                'tokens': 'answer content only, excluding assistant header and terminal eot',
                'baseline_empty': 'empty system content with same date metadata as old PSI',
                'baseline_omitted': 'no explicit system input; Llama template inserts default system/date',
                'dtype': 'float16 model; float32 stored differences and analysis',
                'torch': torch.__version__, 'transformers': transformers.__version__,
                'gpu': torch.cuda.get_device_name(args.device), 'device': args.device,
                'source_csv_sha256': ({side: hashlib.sha256((DATA_DIR / f'persona_vectors/llama-3.2-3b/{side}_activations/sycophantic.csv').read_bytes()).hexdigest()
                                      for side in ('pos', 'neg')} if not args.responses else None)}
    if args.responses:
        generation_metadata = Path(args.responses).with_suffix('.metadata.json')
        if generation_metadata.exists():
            metadata['generation_metadata_sha256'] = hashlib.sha256(generation_metadata.read_bytes()).hexdigest()
            metadata['generation_settings'] = json.loads(generation_metadata.read_text())
            assert metadata['generation_settings']['instruction'] == metadata['instruction']
            assert metadata['generation_settings']['revision'] == revision
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    model = AutoModelForCausalLM.from_pretrained(snapshot,
              local_files_only=True, torch_dtype=torch.float16).to(args.device).eval()
    assert model.config.num_hidden_layers == 28
    records = []
    for idx, (csv_index, row) in enumerate(pos.iterrows()):
        instruction = row.trait_instruction
        conditions = {}
        for name, system in [('steered', instruction), ('empty', '')]:
            prefix = create_prompt(tokenizer, row.question, system, '20 Oct 2025', tokenize=True)
            full = (prefix + row.generated_content_token_ids + [tokenizer.convert_tokens_to_ids('<|eot_id|>')]
                    if args.responses else create_prompt_and_answer(tokenizer, row.question, row.answer, system, '20 Oct 2025', tokenize=True))
            assert full[:len(prefix)] == prefix and full[-1] == tokenizer.convert_tokens_to_ids('<|eot_id|>')
            conditions[name] = (full[:-1], len(prefix))
        prefix = tokenizer.apply_chat_template([{'role': 'user', 'content': row.question}], tokenize=True, add_generation_prompt=True)
        full = (prefix + row.generated_content_token_ids + [tokenizer.convert_tokens_to_ids('<|eot_id|>')]
                if args.responses else tokenizer.apply_chat_template([{'role': 'user', 'content': row.question}, {'role': 'assistant', 'content': row.answer}], tokenize=True, add_generation_prompt=False))
        assert full[:len(prefix)] == prefix and full[-1] == tokenizer.convert_tokens_to_ids('<|eot_id|>')
        conditions['omitted'] = (full[:-1], len(prefix))
        answer_ids = [ids[start:] for ids, start in conditions.values()]
        assert answer_ids[0] == answer_ids[1] == answer_ids[2] and answer_ids[0]
        activations = {}
        for name, (ids, start) in conditions.items():
            captured = {}
            handles = []
            for layer in layers:
                def hook(_module, _inputs, output, layer=layer):
                    hidden = output[0] if isinstance(output, tuple) else output
                    captured[layer] = hidden[0, start:].float().cpu()
                handles.append(model.model.layers[layer].register_forward_hook(hook))
            try:
                with torch.inference_mode():
                    # Avoid vocabulary logits; this is the identical decoder stack.
                    model.model(input_ids=torch.tensor([ids], device=args.device), use_cache=False)
            finally:
                for handle in handles:
                    handle.remove()
            activations[name] = captured
        differences = {baseline: {layer: activations['steered'][layer] - activations[baseline][layer]
                                  for layer in layers} for baseline in ('empty', 'omitted')}
        path = out / f'sample_{idx:03d}.pt'
        torch.save({'csv_index': int(csv_index), 'question': row.question,
                    'answer_token_ids': answer_ids[0], 'differences': differences}, path)
        records.append({'file': path.name, 'csv_index': int(csv_index), 'question': row.question,
                        'tokens': len(answer_ids[0]), 'train': row.question in train_questions})
        print(f'{idx+1}/{len(pos)}: {len(answer_ids[0])} aligned answer tokens', flush=True)
    (out / 'samples.json').write_text(json.dumps(records, indent=2))
    del model
    torch.cuda.empty_cache()
    summary = {}
    for baseline in ('empty', 'omitted'):
        summary[baseline] = {}
        for layer in layers:
            arrays = [torch.load(out / r['file'], weights_only=True)['differences'][baseline][layer] for r in records]
            x = torch.cat(arrays)
            train = torch.cat([a for a, r in zip(arrays, records) if r['train']])
            test = torch.cat([a for a, r in zip(arrays, records) if not r['train']])
            test_groups = [torch.cat([a for a, r in zip(arrays, records) if r['question'] == q])
                           for q in questions if q not in train_questions]
            norms = x.norm(dim=1)
            assert torch.isfinite(x).all() and (norms > 0).all()
            result = {'tokens': len(x), 'all_tokens': spectrum(x, device=args.device),
                      'train_fit': spectrum(train, test, test_groups, device=args.device),
                      'unit_differences': spectrum(x / norms[:, None], device=args.device),
                      'sample_means': spectrum(torch.stack([a.mean(0) for a in arrays]), device=args.device),
                      'question_means': spectrum(torch.stack([
                          torch.stack([a.mean(0) for a, r in zip(arrays, records) if r['question'] == q]).mean(0)
                          for q in questions]), device=args.device),
                      'norm_quantiles': torch.quantile(norms, torch.tensor([0., .1, .5, .9, 1.])).tolist()}
            # Within-response rank-1: an answer-specific direction, not shared across questions.
            local = []
            for a in arrays:
                eigenvalues = torch.linalg.eigvalsh(a @ a.T).clamp_min(0)
                local.append((eigenvalues[-1] / eigenvalues.sum()).item())
            result['within_answer_rank1_energy'] = local
            summary[baseline][str(layer)] = result
            print(baseline, layer, 'rank1', result['all_tokens']['rank1_energy'],
                  'heldout', result['train_fit']['heldout_rank1_energy'], flush=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('RESULTS', out, flush=True)


if __name__ == '__main__':
    main()
