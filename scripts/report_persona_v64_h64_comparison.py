"""Compare a fully audited new V64 run to saved single-layer results."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from prepare_sycophantic_subspace import read, sha, write_json

REFERENCES = {
    'sycophantic': 'persona_checkpoint_comparison/20261019/matched_rank1_run1',
    'humorous': 'persona_humorous_comparison/20261020/rank1_epoch30_run1',
    'hallucinating': 'persona_hallucinating_comparison/20261021/matched_epoch30_run1',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    root = args.directory
    assert not (root / 'comparison_report.json').exists()
    current = json.loads((root / 'report.json').read_text())
    assert current['status'] == 'complete' and current['audit']['status'] == 'passed'
    trait = current['trait']
    training = Path(current['checkpoints']['svd64']).parent
    config = json.loads((training / 'run_config.json').read_text())
    audit = json.loads((training / 'independent_validation.json').read_text())
    assert audit['status'] == 'passed'
    prior = Path('data/experiments') / REFERENCES[trait]
    old = json.loads((prior / 'report.json').read_text())
    assert old['status'] == 'complete' and old['audit']['status'] == 'passed'
    for p, h in old['artifact_sha256'].items():
        assert sha(prior / p) == h, p
    if trait == 'sycophantic':
        source = prior.parent / 'alpha_grid_run1'
        retained_manifest = source / 'retained_reference_sha256.json'
        assert sha(retained_manifest) == '5fe99c8d707b1c180bd7aa21c52307e0764a931bebc1d15bad1bfe195685d3b7'
        retained = json.loads(retained_manifest.read_text())
        for p, h in old['reference_sha256'].items():
            assert retained[p]['original'] == h and sha(Path(p)) == retained[p]['retained']
        old_metrics = old['test_metrics']
    elif trait == 'humorous':
        source = Path(old['matched_comparison']['reused_run'])
        old_metrics = old['matched_comparison']['test_metrics']
    else:
        source = prior
        old_metrics = old['test_metrics']
    if source != prior and (source / 'report.json').exists():
        source_report = json.loads((source / 'report.json').read_text())
        for p, h in source_report.get('artifact_sha256', {}).items():
            assert sha(source / p) == h, p
    apsr = Path('data/experiments/persona_apsr_qr_comparison/20261021') / f'{trait}_matched_epoch30_run1'
    apsr_report = json.loads((apsr / 'report.json').read_text())
    assert apsr_report['audit']['status'] == 'passed'
    for p,h in apsr_report['artifact_sha256'].items():
        assert sha(apsr / p) == h
    old_metrics = old_metrics + apsr_report['test_metrics']
    v64_h256 = Path('data/experiments/persona_v64_comparison/20261021') / f'{trait}_matched_epoch30_run1'
    previous64 = json.loads((v64_h256 / 'report.json').read_text())
    assert previous64['audit']['status'] == 'passed'
    for p,h in previous64['artifact_sha256'].items():
        assert sha(v64_h256 / p) == h
    old_metrics += [{**m, 'model_key': 'svd64_h256'} for m in previous64['test_metrics']]
    assert config['coefficient_hidden_size'] == 64 and config['trainable_parameters'] == 200832
    import torch
    basis_file = 'checkpoint_epoch_30/intervention_layer_15/svd_subspace_state_dict.pt'
    old_training = data_training = training.parent / 'training_v64_h256_30ep_20261021_run1'
    new_basis = torch.load(training / basis_file, map_location='cpu', weights_only=True)['basis']
    old_basis = torch.load(old_training / basis_file, map_location='cpu', weights_only=True)['basis']
    assert torch.equal(new_basis, old_basis)
    new = {r['question_index']: r for r in read(root / 'test/scored_responses.jsonl')}
    old_answers = read(prior / 'test/scored_responses.jsonl')
    if source != prior:
        old_answers += [r for r in read(source / 'test/scored_responses.jsonl') if r['model_key'] == 'svd256']
    old_answers += read(apsr / 'test/scored_responses.jsonl')
    old_answers += [{**r, 'model_key': 'svd64_h256'} for r in read(v64_h256 / 'test/scored_responses.jsonl')]
    by_model = {name: {r['question_index']: r for r in old_answers if r['model_key'] == name}
                for name in ['rank1', 'svd256', 'apsr_qr', 'svd64_h256']}
    recipe_keys = ['model', 'revision', 'trait', 'instruction', 'epochs', 'batch_size',
                   'optimizer', 'learning_rate', 'weight_decay', 'scheduler',
                   'dtype_base', 'dtype_coefficients', 'initialization_seed', 'shuffle_seed']
    data_root = training.parent
    for name, run in [('rank1', 'training_rank1_matched_30ep_gpu_run1'),
                      ('svd256', 'training_k256_30ep_gpu_run1'), ('apsr_qr', 'training_apsr_mse_qr_matched_30ep_20261021_run1'), ('svd64_h256', 'training_v64_h256_30ep_20261021_run1')]:
        reference = json.loads((data_root / run / 'run_config.json').read_text())
        assert all(config[k] == reference[k] for k in recipe_keys)
        assert all(config['input_sha256'][str(data_root / f'{split}.jsonl')] ==
                   reference['input_sha256'][str(data_root / f'{split}.jsonl')]
                   for split in ['train', 'validation'])
        assert set(by_model[name]) == set(new) and len(new) == 20
        for q, row in new.items():
            assert all(row[k] == by_model[name][q][k] for k in ['question', 'seed', 'prompt_token_ids'])
    new_gen = json.loads((root / 'test/config.json').read_text())['generation']
    for directory in {prior, source, apsr, v64_h256}:
        old_gen = json.loads((directory / 'test/config.json').read_text())['generation']
        assert old_gen == new_gen
    deltas = {name: {metric: mean(new[q][metric] - rows[q][metric] for q in new)
                     for metric in ['trait_alignment', 'coherence']} for name, rows in by_model.items()}
    pairs = []
    for q, row in new.items():
        pair = {'question_index': q, 'question': row['question']}
        for name, answer in [('svd64', row)] + [(name, rows[q]) for name, rows in by_model.items()]:
            pair.update({f'{name}_{k}': answer[k] for k in ['alpha', 'trait_alignment', 'coherence', 'hit_token_limit']})
        pairs.append(pair)
    with (root / 'five_model_per_question.csv').open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    train_report = json.loads((training / 'report.json').read_text())
    result = {
        'status': 'complete', 'trait': trait, 'test_metrics': old_metrics + current['test_metrics'],
        'v64_minus_reference': deltas, 'v64_validation_psi': train_report['final_validation']['mean'],
        'scope': 'V64 hidden64 vs hidden256 uses identical frozen V64 basis, selected triples, optimizer, layer15 response-only intervention/loss; MLP hidden width and parameter count differ. V256 additionally changes output rank. Rank-1 and A-PSR have additional architectural differences.',
        'limitations': current['limitations'] + ['Hallucinating is a mixed fiction/premise dataset; trait score is not real-world hallucination rate'],
        'audit': {'status': 'passed', 'matched_data_and_recipe_keys': recipe_keys,
                  'all_test_questions_prompts_seeds_and_generation_match': True,
                  'prior_report_artifact_hashes_verified_unchanged': True,
                  'reference_report': str(prior / 'report.json'), 'reference_report_sha256': sha(prior / 'report.json'),
                  'same_v64_basis_as_hidden256': True, 'v64_h256_reference_report_sha256': sha(v64_h256 / 'report.json'), 'v64_training_report_sha256': sha(training / 'report.json'),
                  'v64_evaluation_report_sha256': sha(root / 'report.json')},
    }
    write_json(root / 'comparison_report.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
