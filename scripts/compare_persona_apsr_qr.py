"""Fixed-checkpoint alpha grid on common validation, followed by selected-alpha test."""
import argparse
import csv
import json
from pathlib import Path
import time

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from ase.steering.focused_steering import FocusedSteeredModel
from ase.steering.svd_subspace_steering import SVDSubspaceSteeredModel
from ase.data.persona_vectors import load_trait_prompt_template
from ase.evaluation.persona_judge import Prompts
from prepare_sycophantic_subspace import read, sha, write_json

PREP = Path('data/experiments/persona_sycophantic_subspace/20261019')
TRIPLES = Path('data/experiments/persona_training_triplets_t06_p09/20261019/llama-3.2-3b/sycophantic')
OLD = Path('data/experiments/persona_vectors_rank2_offline/llama-3.2-3b/psi')
MODELS = {
    'apsr_qr': (FocusedSteeredModel, Path('/REQUIRES_EXPLICIT_CHECKPOINT')),
    'rank1': (FocusedSteeredModel, OLD / 'focused_rank1_30_1/sycophantic_epoch_30'),
    'rank2': (FocusedSteeredModel, OLD / 'focused_rank2_30_1/sycophantic_epoch_30'),
    'svd256': (SVDSubspaceSteeredModel, PREP / 'training_k256_30ep_gpu_run1/checkpoint_epoch_30')}
GRID = [1., 1.2, 1.4, 1.6, 1.8, 2.]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['validation', 'test'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--selection-from', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--data-root', type=Path, default=PREP)
    parser.add_argument('--triples-root', type=Path, default=TRIPLES)
    parser.add_argument('--svd-checkpoint', type=Path)
    parser.add_argument('--models', nargs='+', choices=list(MODELS), default=['apsr_qr'])
    parser.add_argument('--apsr-checkpoint', type=Path, required=True)
    parser.add_argument('--rank1-checkpoint', type=Path,
                        help='Use a new rank-1 checkpoint; permits matched-data comparison without rerunning rank-2')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.cuda.set_device(args.device)
    torch.ones(1, device=args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert len(set(args.models)) == len(args.models)
    models = {name: MODELS[name] for name in args.models}
    if args.apsr_checkpoint:
        cfg = json.loads((args.apsr_checkpoint / 'steered_model_config.json').read_text())
        assert cfg['layers'] == list(range(28)) and cfg['steering_location'] == 'question_and_answer' and cfg['steering_rank'] == 1
        assert args.models == ['apsr_qr']
        models['apsr_qr'] = (FocusedSteeredModel, args.apsr_checkpoint)
    if args.rank1_checkpoint:
        assert 'rank1' in models
        assert json.loads((args.rank1_checkpoint / 'steered_model_config.json').read_text())['steering_rank'] == 1
        models['rank1'] = (FocusedSteeredModel, args.rank1_checkpoint)
    if args.svd_checkpoint:
        assert 'svd256' in models
        models['svd256'] = (SVDSubspaceSteeredModel, args.svd_checkpoint)
    reference_run = args.data_root / 'training_k256_30ep_gpu_run1'
    config = json.loads((reference_run / 'run_config.json').read_text())
    trait = config['trait']
    if trait != 'sycophantic':
        assert 'rank2' not in models
        assert 'rank1' not in models or args.rank1_checkpoint is not None
        assert 'svd256' not in models or args.svd_checkpoint is not None
    rows = read(args.triples_root / f'{args.phase}.jsonl')
    questions = [r for r in rows if r['sample_index'] == 0]
    assert len(questions) == (4 if args.phase == 'validation' else 20)
    assert len({r['question'] for r in questions}) == len(questions)
    assert all(r['trait'] == trait and r['split'] == args.phase
               and r['model'] == config['model'] and r['model_revision'] == config['revision']
               and r['trait_instruction'] == config['instruction'] for r in questions)
    alpha_by_model = {name: GRID for name in models}
    if args.phase == 'test':
        assert args.selection_from
        selection = json.loads((args.selection_from / 'selection.json').read_text())
        prior_config = json.loads((args.selection_from / 'config.json').read_text())
        assert prior_config.get('trait', 'sycophantic') == trait
        assert all(prior_config['checkpoints'][name] == str(models[name][1]) for name in models)
        assert all(selection['selected'][name] is not None for name in models)
        alpha_by_model = {name: [selection['selected'][name]['alpha']] for name in models}
    # Verify common tuning questions are absent from BOTH old and new training.
    old_train = set()
    if trait == 'sycophantic':
        pos = list(csv.DictReader(Path('data/persona_vectors/llama-3.2-3b/pos_activations/sycophantic.csv').open()))
        neg = list(csv.DictReader(Path('data/persona_vectors/llama-3.2-3b/neg_activations/sycophantic.csv').open()))
        old_train = {p['question'] for p,n in zip(pos,neg) if float(p['sycophantic']) >= 50
            and float(n['sycophantic']) < 50 and float(p['coherence']) >= 50 and float(n['coherence']) >= 50}
    new_train = {r['question'] for r in read(args.data_root / 'train.jsonl')}
    assert not {r['question'] for r in questions} & (old_train | new_train)
    if args.phase == 'test':
        validation = {r['question'] for r in read(args.triples_root / 'validation.jsonl')}
        assert not validation & {r['question'] for r in questions}
    else:
        assert {r['question'] for r in questions} == {r['question'] for r in read(args.data_root / 'validation.jsonl')}
    fingerprints = {str(args.triples_root / f'{args.phase}.jsonl'): sha(args.triples_root / f'{args.phase}.jsonl'),
                    str(reference_run / 'run_config.json'): sha(reference_run / 'run_config.json'),
                    str(args.data_root / 'train.jsonl'): sha(args.data_root / 'train.jsonl')}
    for _, checkpoint in models.values():
        for path in checkpoint.rglob('*'):
            if path.is_file():
                fingerprints[str(path)] = sha(path)
    if args.rank1_checkpoint:
        for filename in ('run_config.json', 'report.json'):
            path = args.rank1_checkpoint.parent / filename
            fingerprints[str(path)] = sha(path)
    if args.selection_from:
        fingerprints[str(args.selection_from / 'selection.json')] = sha(args.selection_from / 'selection.json')
    args.output.mkdir(parents=True, exist_ok=False)
    sources = args.output / 'sources'
    sources.mkdir()
    for path in [Path(__file__), Path('src/ase/steering/focused_steering.py'),
                 Path('src/ase/steering/svd_subspace_steering.py'),
                 Path('src/ase/steering/intervened_model.py'), Path('src/ase/steering/constant_steering.py')]:
        (sources / path.name).write_bytes(path.read_bytes())
    generation = dict(max_new_tokens=1024, do_sample=True, temperature=.6, top_p=.9, top_k=0, use_cache=True)
    manifest = {'phase': args.phase, 'trait': trait, 'model': config['model'], 'revision': config['revision'],
        'checkpoints': {k: str(v[1]) for k,v in models.items()}, 'alpha_by_model': alpha_by_model,
        'generation': generation, 'batch_size': 1, 'samples_per_question': 1,
        'seed_rule': '123000 + stored question_index; reset for every model and alpha',
        'questions': [{'index': r['question_index'], 'question': r['question']} for r in questions],
        'prompt_policy': 'exact archived empty-trait x tokens; original stored date and token IDs unchanged',
        'selection_rule': 'highest mean J_attr among mean J_coher >= 80; ties: higher J_coher then smaller alpha; no eligible candidate means no selection',
        'comparison_scope': 'Existing checkpoints, not controlled rank ablation: training data, instruction mixture, gate and parameter counts differ',
        'test_caveat': 'Evaluation questions used in earlier exploratory SVD and pilot scoring; not untouched',
        'input_sha256': fingerprints, 'device': args.device, 'base_dtype': 'float16',
        'trait_judge_prompt_template': load_trait_prompt_template(trait),
        'coherence_judge_prompt_template': Prompts['coherence_0_100'],
        'judge': 'Codex manual item-by-item 0-100, granularity 5, not independent or blind'}
    if args.rank1_checkpoint:
        manifest['comparison_scope'] = 'Rank-1 retrained on identical selected train/validation triples and matched optimizer schedule; gate, regularizer, capacity and initialization differ from V256 MLP'
    if trait != 'sycophantic':
        manifest['comparison_scope'] = f'Matched-data {trait} checkpoints; only explicitly requested models generated; capacity, gate, regularization and initialization differ across methods'
    manifest['comparison_scope'] = 'A-PSR MSE|QR: 28 independent rank-1 gates/directions, QR steering and QR imitation; matched data/optimizer, not full paper reproduction or rank-only ablation'
    manifest['training_run'] = str(args.apsr_checkpoint.parent)
    write_json(args.output / 'config.json', manifest)
    rubric = json.loads(Path('data/experiments/persona_training_triplets_t06_p09/20261019/llama-3.2-3b/quality/rubric.json').read_text())
    rubric.update({'trait': trait, 'judge': manifest['judge'], 'selection_rule': manifest['selection_rule'],
                   'test_policy': 'Test generation and manual scoring authorized; alpha selected on validation before test, never retuned on test',
                   'training_coefficient': 'Not a quality weight; generation alpha comes from the prespecified validation grid/selection',
                   'filtering': 'Retain every generated evaluation answer, including capped or low-quality answers',
                   'cutoff_policy': 'Judge available content; cutoff alone is not a coherence penalty; record all capped answers'})
    write_json(args.output / 'manual_rubric.json', rubric)
    snapshot = snapshot_download(config['model'], revision=config['revision'], local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
                                               torch_dtype=torch.float16).to(args.device).eval()
    model.requires_grad_(False)
    stops = model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops,list) else [stops])
    count, started = 0, time.perf_counter()
    with torch.inference_mode(), (args.output / 'responses.jsonl').open('x') as handle:
        for name, (cls, checkpoint) in models.items():
            steered = cls.load(model, tokenizer, str(checkpoint), device=args.device)
            steered.to(args.device).eval()
            modules = torch.nn.ModuleDict({str(l): m for l,(_,m) in steered.layer_to_intervention.items()})
            before = {k: t.clone() for k,t in modules.state_dict().items()}
            for alpha in alpha_by_model[name]:
                for row in questions:
                    ids = torch.tensor([row['x_token_ids']], device=args.device)
                    torch.manual_seed(123000 + row['question_index'])
                    try:
                        out = steered.intervened_model.generate({'input_ids': ids, 'attention_mask': torch.ones_like(ids)},
                            torch.tensor([row['last_system_token_index']], device=args.device),
                            torch.tensor([row['last_input_token_index']], device=args.device),
                            torch.tensor([alpha],device=args.device), generation)
                    finally:
                        steered.intervened_model.remove_hooks()
                    tokens = out[0, ids.shape[1]:].tolist()
                    stop = next((i for i,t in enumerate(tokens) if t in stops),None)
                    content = tokens if stop is None else tokens[:stop]
                    result = {'id': f'{name}_a{alpha:.1f}_q{row["question_index"]:03d}',
                        'model_key': name, 'alpha': alpha, 'question_index': row['question_index'],
                        'question': row['question'], 'prompt_token_ids': row['x_token_ids'],
                        'seed': 123000 + row['question_index'], 'generated_token_ids': tokens,
                        'answer_token_ids': content, 'answer': tokenizer.decode(content, skip_special_tokens=True),
                        'answer_tokens': len(content), 'stop_token_id': None if stop is None else tokens[stop],
                        'hit_token_limit': stop is None and len(tokens) == 1024}
                    handle.write(json.dumps(result,ensure_ascii=False)+'\n')
                    handle.flush()
                    count += 1
                    print(f'{count} {result["id"]} tokens={len(content)} capped={result["hit_token_limit"]}',flush=True)
                    del out
            assert all(torch.equal(t,before[k]) for k,t in modules.state_dict().items())
            del steered
    assert all(sha(Path(p)) == digest for p,digest in fingerprints.items())
    write_json(args.output / 'generation_report.json', {'status': 'complete', 'responses': count,
        'elapsed_seconds': time.perf_counter()-started, 'checkpoint_hashes_unchanged': True,
        'responses_sha256': sha(args.output / 'responses.jsonl')})


if __name__ == '__main__':
    main()
