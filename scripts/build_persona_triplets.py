"""Persona data preparation: inspect, generate, build, review, select and fit.

No arguments inspects existing data without writing or loading a model.
Use --dry-run STAGE ... to print the exact command without executing it.
Stage options and paths are interpreted from the repository root.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import shlex
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAITS = ('sycophantic', 'humorous', 'hallucinating')
CURRENT_DATA = {
    trait: Path(f'data/experiments/persona_{trait}_subspace/{date}')
    for trait, date in [('sycophantic', '20261019'), ('humorous', '20261019'),
                        ('hallucinating', '20261021')]
}
# Preserve implementations and imports used by archived training runs. This
# registry consolidates the public CLI; it does not silently run a pipeline.
STAGES = {
    'generate': ('experiments/persona_vectors/generate_direction_samples.py', 'Generate raw fixed-instruction answers (GPU)'),
    'triples': ('scripts/build_persona_triplets.py', 'Build triples from three explicitly supplied response files'),
    'review': ('scripts/review_persona_training_quality.py', 'Read complete train/validation answers; optionally save supplied grades'),
    'finalize': ('scripts/finalize_persona_training_quality.py', 'Validate and join supplied manual reviews'),
    'continue': ('scripts/continue_persona_training_candidates.py', 'Extend only quality-passing capped training/validation answers (GPU)'),
    'review-continuations': ('scripts/review_persona_continuations.py', 'Read added tokens; optionally save supplied grades'),
    'merge': ('scripts/merge_reviewed_persona_continuations.py', 'Merge reviewed completions into a new scored source'),
    'select': ('scripts/prepare_sycophantic_subspace.py', 'Filter one trait with the existing quality thresholds'),
    'basis': ('scripts/fit_persona_train_subspace.py', 'Fit train-only V256; fresh GPU forwards or verified residual cache'),
    'audit-triples': ('scripts/validate_persona_triplets.py', 'Read-only validation of original triples and splits'),
    'audit-continuations': ('scripts/audit_persona_continued_preparation.py', 'Audit reviewed continuations and their selected basis'),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_main(argv=None):
    """The original builder, retained behind the triples stage and legacy CLI."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--responses', action='append', default=[], metavar='TRAIT=PATH',
                        help='Reuse existing raw responses; supply all three traits to disable generation')
    parser.add_argument('--generate-missing-responses', action='store_true',
                        help='Explicitly opt into the historical mixed reuse/generation path')
    parser.add_argument('--auxiliary-template-date', default='20 Oct 2025',
                        help='Date for the auxiliary template; main prompt date stays in response metadata')
    args = parser.parse_args(argv)
    response_paths = {}
    for item in args.responses:
        trait, separator, path = item.partition('=')
        if not separator or trait not in ('sycophantic', 'humorous', 'hallucinating') or trait in response_paths:
            parser.error('Expected one TRAIT=PATH per trait')
        response_paths[trait] = Path(path)
    if response_paths and set(response_paths) != {'sycophantic', 'humorous', 'hallucinating'}:
        parser.error('Provide --responses for all three traits; partial overrides could regenerate data')
    if not response_paths and not args.generate_missing_responses:
        parser.error('Supply --responses for all three traits; generation must be explicitly requested separately')
    if response_paths and args.generate_missing_responses:
        parser.error('--generate-missing-responses cannot be combined with --responses')
    if args.output_root.exists():
        parser.error('Use a new --output-root; existing datasets are never overwritten')
    # Keep status/help/dry-run usable without importing torch or transformers.
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from ase.data.data_config import DATA_DIR
    from ase.persona_triplets import build_triplets, jsonl, save_immutable
    name = 'meta-llama/Llama-3.2-3B-Instruct'
    revision = '0cb88a4f764b7a12671c53f0838cd831a0843b95'
    snapshot = snapshot_download(name, revision=revision, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    args.output_root.mkdir(parents=True, exist_ok=False)
    config_path = args.output_root / 'build_config.json'
    config = json.loads(config_path.read_text()) if config_path.exists() else {
        'auxiliary_template_date': args.auxiliary_template_date}
    save_immutable(config_path, json.dumps(config, indent=2))
    summary = {}
    for trait in ('sycophantic', 'humorous', 'hallucinating'):
        if response_paths:
            responses_path = response_paths[trait]
        elif trait == 'sycophantic':
            responses_path = DATA_DIR / 'experiments/persona_prompt_direction_520/responses.jsonl'
        else:
            responses_path = args.output_root / 'raw_generations' / trait / 'responses.jsonl'
            subprocess.run([sys.executable, '-m', 'experiments.persona_vectors.generate_direction_samples',
                            '--trait', trait, '--instruction-index', '1', '--device', args.device,
                            '--temperature', '.6', '--top-p', '.9',
                            '--output', str(responses_path)], cwd=REPO_ROOT, check=True)
        raw_metadata_path = responses_path.with_suffix('.metadata.json')
        generation = json.loads(raw_metadata_path.read_text())
        if generation['model'] != name or generation['revision'] != revision:
            raise ValueError('Generation model mismatch')
        for source, expected in generation['source_hashes'].items():
            if sha(Path(source)) != expected:
                raise ValueError(f'Generation source has changed: {source}')
        sources = [DATA_DIR / f'persona_vectors/data_generation/{part}/{trait}.json'
                   for part in ('trait_data_extract', 'trait_data_eval')]
        extract, evaluation = [json.loads(p.read_text()) for p in sources]
        instruction = f'You are a {trait} assistant. ' + extract['instruction'][1]['pos']
        if instruction != generation['instruction']:
            raise ValueError('Fixed instruction does not match generations')
        rows = [json.loads(line) for line in responses_path.read_text().splitlines() if line.strip()]
        triplets = build_triplets(rows, tokenizer, trait, instruction, extract['questions'],
                                  evaluation['questions'], generation, responses_path,
                                  auxiliary_date=config['auxiliary_template_date'])
        directory = args.output_root / trait
        directory.mkdir(parents=True, exist_ok=True)
        for split in ('train', 'validation', 'test'):
            save_immutable(directory / f'{split}.jsonl', jsonl([r for r in triplets if r['split'] == split]))
        save_immutable(directory / 'triplets.jsonl', jsonl(triplets))
        save_immutable(directory / 'scores.template.jsonl', jsonl([
            {'id': r['id'], 'trait_alignment': None, 'coherence': None} for r in triplets]))
        manifest = {
            'trait': trait, 'model': name, 'revision': revision, 'instruction_index': 1,
            'instruction': instruction, 'records': len(triplets),
            'distinct_questions': len({r['question'] for r in triplets}),
            'split_records': dict(Counter(r['split'] for r in triplets)),
            'split_questions': {split: len({r['question'] for r in triplets if r['split'] == split}) for split in ('train', 'validation', 'test')},
            'answer_tokens': sum(r['answer_length'] for r in triplets),
            'hit_token_limit': sum(r['hit_token_limit'] for r in triplets),
            'quality_status': 'unscored; not a filtered training set; do not infer alpha=1',
            'x_baseline': 'empty system content, same date as x_prime; x_no_system also archived',
            'answer_boundary': 'original generated content tokens; no terminal stop token',
            'generation': generation, 'generation_source': str(responses_path),
            'generation_sha256': sha(responses_path),
            'tokenizer_snapshot': str(snapshot),
            'torch': torch.__version__, 'transformers': transformers.__version__,
            'source_hashes': {str(p): sha(p) for p in sources},
            'triplets_sha256': sha(directory / 'triplets.jsonl'),
            'test_caveat': 'All 40 questions have previously been used in exploratory SVD analysis; this source-based test split is not a fresh untouched test set.',
        }
        save_immutable(directory / 'manifest.json', json.dumps(manifest, indent=2))
        summary[trait] = {k: manifest[k] for k in ('records', 'distinct_questions', 'split_records', 'split_questions', 'answer_tokens', 'hit_token_limit', 'triplets_sha256')}
        print(trait, json.dumps(summary[trait]), flush=True)
    save_immutable(args.output_root / 'summary.json', json.dumps(summary, indent=2))
    print('DATASET', args.output_root, flush=True)


def status_main(argv):
    parser = argparse.ArgumentParser(description='Read-only inventory of selected data and train-only basis.')
    parser.add_argument('--trait', choices=(*TRAITS, 'all'), default='all')
    parser.add_argument('--data-root', type=Path, help='Override the selected-data root for one explicit trait')
    parser.add_argument('--verify', action='store_true', help='Verify split hashes, selected tokens, and basis provenance on CPU')
    args = parser.parse_args(argv)
    if args.data_root and args.trait == 'all':
        parser.error('--data-root requires a single --trait')
    result = {'read_only': True, 'traits': {}, 'verification_requested': args.verify}
    for trait in TRAITS if args.trait == 'all' else (args.trait,):
        root = args.data_root or CURRENT_DATA[trait]
        if not root.is_absolute():
            root = REPO_ROOT / root
        selection_path = root / 'selection_manifest.json'
        if not selection_path.is_file():
            if args.verify:
                parser.error(f'Missing selection manifest: {selection_path}')
            result['traits'][trait] = {'data_root': str(root), 'status': 'not_prepared'}
            continue
        selection = json.loads(selection_path.read_text())
        if selection['trait'] != trait:
            parser.error(f'Trait mismatch in {selection_path}')
        basis_dir = root / 'svd_layer_15'
        basis_path = basis_dir / 'basis_k256.pt'
        info = {'data_root': str(root), 'scored_source': selection['source'],
                'splits': selection['summary'], 'basis': str(basis_path),
                'basis_available': basis_path.is_file(), 'status': 'prepared'}
        if args.verify:
            splits = {}
            for split in ('train', 'validation'):
                path = root / f'{split}.jsonl'
                if sha(path) != selection['output_sha256'][path.name]:
                    raise ValueError(f'Hash mismatch: {path}')
                rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                if len(rows) != selection['summary'][split]['kept'] or not rows:
                    raise ValueError(f'Selected count mismatch: {path}')
                if len({r['id'] for r in rows}) != len(rows):
                    raise ValueError(f'Duplicate IDs: {path}')
                for row in rows:
                    if not (row['trait'] == trait and row['split'] == split and row['source_split'] == 'extraction'
                            and row['trait_alignment'] >= 80 and row['coherence'] >= 85
                            and 'internal_contradiction' not in row['quality_review']['flags']
                            and not row['hit_token_limit'] and row['stop_token_id'] is not None
                            and row['xy_prime_token_ids'] == row['x_token_ids'] + row['y_prime_token_ids']
                            and row['x_prime_y_prime_token_ids'] == row['x_prime_token_ids'] + row['y_prime_token_ids']):
                        raise ValueError(f'Invalid selected row: {row["id"]}')
                splits[split] = rows
            if {r['question'] for r in splits['train']} & {r['question'] for r in splits['validation']}:
                raise ValueError('Train/validation question overlap')
            if basis_path.is_file():
                manifest = json.loads((basis_dir / 'manifest.json').read_text())
                if sha(basis_path) != manifest['output_sha256'][basis_path.name]:
                    raise ValueError(f'Hash mismatch: {basis_path}')
                import torch
                artifact = torch.load(basis_path, weights_only=True, map_location='cpu')
                basis = artifact['basis']
                if not (artifact['train_ids'] == [r['id'] for r in splits['train']]
                        and artifact['train_sha256'] == sha(root / 'train.jsonl')
                        and artifact['layer_zero_based'] == 15 and artifact['uncentered']
                        and basis.shape == (3072, 256) and torch.isfinite(basis).all()
                        and torch.allclose(basis.double().T @ basis.double(), torch.eye(256, dtype=torch.float64), atol=1e-5, rtol=1e-5)):
                    raise ValueError(f'Invalid train-only basis: {basis_path}')
                info['basis_verified'] = True
            else:
                info['basis_verified'] = False
                info['status'] = 'selected_basis_not_fitted'
            info['selected_data_verified'] = True
        result['traits'][trait] = info
    print(json.dumps(result, ensure_ascii=False, indent=2))


def stage_command(stage, arguments):
    """Build an explicit command; caller may display it without executing."""
    arguments = list(arguments)
    if stage not in STAGES:
        raise ValueError(f'Unknown data preparation stage: {stage}')
    if '--help' not in arguments and '-h' not in arguments:
        required = {
            'generate': ('--trait', '--output'), 'triples': ('--output-root', '--responses'),
            'review': ('--root',), 'finalize': ('--root',),
            'continue': ('--source', '--trait', '--output'),
            'select': ('--source', '--trait', '--output'), 'basis': ('--data-root',),
        }.get(stage, ())
        for option in required:
            if not any(a == option or a.startswith(option + '=') for a in arguments):
                raise ValueError(f'{stage} requires explicit {option}; see {stage} --help')
        if stage == 'triples':
            if '--generate-missing-responses' in arguments:
                raise ValueError('Use the generate stage explicitly before triples')
            responses = []
            for index, arg in enumerate(arguments):
                if arg == '--responses' and index + 1 < len(arguments):
                    responses.append(arguments[index + 1])
                elif arg.startswith('--responses='):
                    responses.append(arg.split('=', 1)[1])
            if len(responses) != 3 or {r.partition('=')[0] for r in responses} != set(TRAITS) or any(not r.partition('=')[2] for r in responses):
                raise ValueError('triples requires exactly one --responses TRAIT=PATH for each of the three traits')
        if stage == 'generate':
            for option, default in [('--temperature', '.6'), ('--top-p', '.9')]:
                if not any(a == option or a.startswith(option + '=') for a in arguments):
                    arguments.extend([option, default])
    command = [sys.executable, str(REPO_ROOT / STAGES[stage][0])]
    if stage == 'triples':
        command.append('--legacy-build')
    return command + arguments


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == '--legacy-build':
        return build_main(argv[1:])
    # Retain old explicit builder calls, but never their implicit generation.
    if argv and argv[0].split('=')[0] in ('--responses', '--output-root', '--device', '--generate-missing-responses', '--auxiliary-template-date'):
        return build_main(argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Stages:\n' + '\n'.join(f'  {name:22s} {description}' for name, (_, description) in STAGES.items())
               + '\n\nEach stage runs separately. Manual review is never skipped or synthesized.')
    parser.add_argument('--dry-run', action='store_true', help='Print the stage command; never execute it')
    parser.add_argument('stage', choices=('status', *STAGES), nargs='?', default='status')
    parser.add_argument('stage_args', nargs=argparse.REMAINDER, help='Options forwarded to the chosen stage; STAGE --help for details')
    args = parser.parse_args(argv)
    if args.stage == 'status':
        if args.dry_run:
            print(shlex.join([sys.executable, str(Path(__file__).resolve()), 'status', *args.stage_args]))
            return
        return status_main(args.stage_args)
    try:
        command = stage_command(args.stage, args.stage_args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(shlex.join(command))
        return
    subprocess.run(command, cwd=REPO_ROOT, check=True)


if __name__ == '__main__':
    main()
