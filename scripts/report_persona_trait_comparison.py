"""Audit validation-selected persona evaluation and save its report and alpha plot."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from prepare_sycophantic_subspace import read, sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--compare-with', type=Path, help='Reuse and verify a previously scored matched-data run')
    args = parser.parse_args()
    root = args.directory
    configs, metrics, question_sets, total = {}, {}, {}, 0
    for phase in ('validation', 'test'):
        directory = root / phase
        config = configs[phase] = json.loads((directory / 'config.json').read_text())
        generated = json.loads((directory / 'generation_report.json').read_text())
        result = metrics[phase] = json.loads((directory / ('selection.json' if phase == 'validation' else 'eval_results.json')).read_text())
        assert generated['status'] == 'complete'
        assert sha(directory / 'responses.jsonl') == generated['responses_sha256'] == result['responses_sha256']
        assert sha(directory / 'manual_scores.jsonl') == result['scores_sha256']
        for path, digest in config['input_sha256'].items():
            assert sha(Path(path)) == digest, path
        responses, manual, scored = [read(directory / filename) for filename in
                                     ('responses.jsonl', 'manual_scores.jsonl', 'scored_responses.jsonl')]
        expected = len(config['questions']) * sum(len(a) for a in config['alpha_by_model'].values())
        assert len(responses) == len(manual) == len(scored) == expected == generated['responses']
        assert len({r['id'] for r in responses}) == expected
        original, grades = {r['id']: r for r in responses}, {r['id']: r for r in manual}
        assert set(original) == set(grades) == {r['id'] for r in scored}
        snapshot = snapshot_download(config['model'], revision=config['revision'], local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        source_path = next(Path(p) for p in config['input_sha256'] if p.endswith(f'/{phase}.jsonl'))
        source = {r['question_index']: r for r in read(source_path) if r['sample_index'] == 0}
        for row in scored:
            old, grade = original[row['id']], grades[row['id']]
            assert all(row[k] == v for k, v in old.items())
            assert all(row[k] == v for k, v in grade.items())
            assert grade['review_method'] == 'codex_manual_entire_answer'
            assert grade['answer_sha256'] == hashlib.sha256(row['answer'].encode()).hexdigest()
            assert tokenizer.decode(row['answer_token_ids'], skip_special_tokens=True) == row['answer']
            assert row['answer_tokens'] == len(row['answer_token_ids'])
            assert row['prompt_token_ids'] == source[row['question_index']]['x_token_ids']
            assert row['question'] == source[row['question_index']]['question']
            assert row['seed'] == 123000 + row['question_index']
            assert row['generated_token_ids'][:row['answer_tokens']] == row['answer_token_ids']
            if row['stop_token_id'] is None:
                assert row['hit_token_limit'] and row['answer_tokens'] == config['generation']['max_new_tokens']
            else:
                assert not row['hit_token_limit']
                assert row['generated_token_ids'][row['answer_tokens']] == row['stop_token_id']
        for summary in result['metrics']:
            group = [r for r in scored if r['model_key'] == summary['model_key'] and r['alpha'] == summary['alpha']]
            assert len(group) == summary['answers'] == len(config['questions'])
            assert len({r['question_index'] for r in group}) == len(group)
            assert mean(r['trait_alignment'] for r in group) == summary['J_attr']
            assert mean(r['coherence'] for r in group) == summary['J_coher']
            assert sum(r['hit_token_limit'] for r in group) == summary['capped']
            assert sum(r['trait_alignment'] >= 80 and r['coherence'] >= 80 for r in group) == summary['both_ge80']
        question_sets[phase] = {q['question'] for q in config['questions']}
        total += expected
    validation, test = configs['validation'], configs['test']
    assert validation['trait'] == test['trait']
    assert validation['checkpoints'] == test['checkpoints']
    assert validation['generation'] == test['generation']
    assert not question_sets['validation'] & question_sets['test']
    for name in validation['checkpoints']:
        eligible = [r for r in metrics['validation']['metrics'] if r['model_key'] == name and r['J_coher'] >= 80]
        selected = max(eligible, key=lambda r: (r['J_attr'], r['J_coher'], -r['alpha']))
        assert selected == metrics['validation']['selected'][name]
        assert test['alpha_by_model'][name] == [selected['alpha']]
    assert test['input_sha256'][str(root / 'validation/selection.json')] == sha(root / 'validation/selection.json')
    historical = json.loads(Path('data/experiments/persona_sycophantic_t06_p09_520/20261018/historical_artifact_verification.json').read_text())['sha256']
    assert all(sha(Path(p)) == digest for p, digest in historical.items())
    comparison, plot_metrics = None, list(metrics['validation']['metrics'])
    if args.compare_with:
        previous = args.compare_with
        prior_report = json.loads((previous / 'report.json').read_text())
        assert prior_report['status'] == 'complete' and prior_report['audit']['status'] == 'passed'
        for relative, digest in prior_report['artifact_sha256'].items():
            assert sha(previous / relative) == digest, relative
        assert prior_report['trait'] == validation['trait']
        own_model, = validation['checkpoints']
        prior_model, = prior_report['checkpoints']
        assert own_model != prior_model
        own_training = json.loads((Path(validation['checkpoints'][own_model]).parent / 'run_config.json').read_text())
        prior_training = json.loads((Path(prior_report['checkpoints'][prior_model]).parent / 'run_config.json').read_text())
        recipe_keys = ['model', 'revision', 'trait', 'instruction', 'layers_to_steer', 'loss_specification',
            'boundary', 'global_alpha', 'epochs', 'batch_size', 'optimizer', 'learning_rate', 'weight_decay',
            'scheduler', 'dtype_base', 'dtype_coefficients', 'initialization_seed', 'shuffle_seed',
            'train_records', 'validation_records', 'train_questions', 'validation_questions']
        assert all(own_training[k] == prior_training[k] for k in recipe_keys)
        assert all(own_training['input_sha256'][p] == h for p, h in prior_training['input_sha256'].items()
                   if p.endswith(('/train.jsonl', '/validation.jsonl')))
        for phase in ('validation', 'test'):
            prior_config = json.loads((previous / phase / 'config.json').read_text())
            assert all(configs[phase][k] == prior_config[k] for k in
                       ('questions', 'generation', 'seed_rule', 'selection_rule', 'model', 'revision'))
            own_answers, prior_answers = [read(p / phase / 'responses.jsonl') for p in (root, previous)]
            own_by_q = {(r['alpha'], r['question_index']): r for r in own_answers}
            for row in prior_answers:
                matched = (own_by_q[(row['alpha'], row['question_index'])] if phase == 'validation'
                           else next(r for r in own_answers if r['question_index'] == row['question_index']))
                assert all(row[k] == matched[k] for k in ('question', 'prompt_token_ids', 'seed'))
        own_test = {r['question_index']: r for r in read(root / 'test/scored_responses.jsonl')}
        prior_test = {r['question_index']: r for r in read(previous / 'test/scored_responses.jsonl')}
        pairs = []
        for q in sorted(own_test):
            left, right = own_test[q], prior_test[q]
            pair = {'question_index': q, 'question': left['question']}
            for name, row in ((own_model, left), (prior_model, right)):
                for key in ('alpha', 'trait_alignment', 'coherence', 'hit_token_limit'):
                    pair[f'{name}_{key}'] = row[key]
            pairs.append(pair)
        with (root / 'per_question_model_comparison.csv').open('x', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)
        comparison = {'reused_run': str(previous), 'reused_report_sha256': sha(previous / 'report.json'),
            'reused_artifacts_verified_unchanged': len(prior_report['artifact_sha256']),
            'matched_training_data_recipe_questions_prompts_seeds_and_generation_verified': True,
            'test_metrics': metrics['test']['metrics'] + prior_report['test_metrics'],
            'mean_difference_current_minus_reused': {key: mean(own_test[q][key] - prior_test[q][key] for q in own_test)
                                                    for key in ('trait_alignment', 'coherence')},
            'scope': 'Same data and recipe; capacity, location gate, regularization and initialization differ; not a rank-only ablation'}
        plot_metrics += prior_report['validation_metrics']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in dict.fromkeys(r['model_key'] for r in plot_metrics):
        group = [r for r in plot_metrics if r['model_key'] == name]
        for metric in ('J_attr', 'J_coher'):
            ax.plot([r['alpha'] for r in group], [r[metric] for r in group], marker='o', label=f'{name} {metric}')
    ax.axhline(80, color='gray', linestyle=':', label='Mean coherence eligibility threshold')
    ax.set(xlabel='Alpha', ylabel='Manual score (0–100)', ylim=(0, 103), title=f'{validation["trait"]}: validation alpha grid')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root / 'validation_alpha_grid.png', dpi=160)
    plt.close(fig)
    sources = root / 'sources'
    sources.mkdir(exist_ok=False)
    for filename in ('report_persona_trait_comparison.py', 'score_persona_checkpoint_comparison.py'):
        (sources / filename).write_bytes((Path('scripts') / filename).read_bytes())
    report = {'status': 'complete', 'trait': validation['trait'], 'checkpoints': test['checkpoints'],
              'generation': test['generation'], 'validation_metrics': metrics['validation']['metrics'],
              'selected': metrics['validation']['selected'], 'test_metrics': metrics['test']['metrics'],
              'judge': test['judge'],
              'limitations': ['Four validation questions; 20 test questions; one sample per question/model/alpha',
                  'Manual scores are subjective, not independent or blind; no external judge API',
                  'Coherence is not an externally fact-checked accuracy metric',
                  'Source test questions previously participated in exploratory SVD; not a fresh untouched test',
                  'Selected alpha is best within the declared grid, not necessarily globally optimal',
                  'Only requested models evaluated here; no causal rank advantage established'],
              'audit': {'status': 'passed', 'responses_manually_scored_once': total,
                  'full_answer_review_hashes_verified': True, 'prompt_token_ids_and_seeds_verified': True,
                  'stored_answer_text_matches_tokens': True, 'selection_recomputed_and_locked_before_test': True,
                  'input_and_checkpoint_hashes_unchanged': True, 'historical_files_unchanged': len(historical)},
              'artifact_sha256': {str(p.relative_to(root)): sha(p) for p in root.rglob('*') if p.is_file()}}
    if comparison is not None:
        report['matched_comparison'] = comparison
    write_json(root / 'report.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'artifact_sha256'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
