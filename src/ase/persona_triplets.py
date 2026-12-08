"""Validated, unscored (x, x_prime, y_prime) records for fixed instructions."""

import hashlib
import json
from collections import Counter

from ase.tokenization_utils import create_prompt, compute_last_system_token_index


def question_splits(extract_questions, eval_questions, seed=123):
    if len(set(extract_questions)) != len(extract_questions) or len(set(eval_questions)) != len(eval_questions):
        raise ValueError('Duplicate source questions')
    if set(extract_questions) & set(eval_questions):
        raise ValueError('Extraction/evaluation questions overlap')
    ordered = sorted(extract_questions, key=lambda q: hashlib.sha256(f'{seed}:{q}'.encode()).digest())
    val = set(ordered[:4])
    return {**{q: ('validation' if q in val else 'train') for q in extract_questions},
            **{q: 'test' for q in eval_questions}}


def build_triplets(responses, tokenizer, trait, instruction, extract_questions,
                   eval_questions, generation_metadata, source_path, auxiliary_date=None):
    splits = question_splits(extract_questions, eval_questions)
    if len(responses) != 520 or len({r['id'] for r in responses}) != 520:
        raise ValueError('Expected 520 unique response IDs')
    counts = Counter(r['question'] for r in responses)
    if set(counts) != set(splits) or set(counts.values()) != {13}:
        raise ValueError('Expected exactly 13 responses per source question')
    question_indices = {q: i for i, q in enumerate(extract_questions + eval_questions)}
    seen = set()
    output = []
    date = generation_metadata['date']
    # Fast-tokenizer len() can rebuild a large vocabulary map; cache it once.
    vocabulary_size = None
    for row in responses:
        q = row['question']
        index, sample = question_indices[q], row['sample_index']
        if row['trait_instruction'] != instruction:
            raise ValueError('Instruction differs across responses')
        if row['question_index'] != index or row['id'] != f'{trait}_q{index:03d}_sample{sample:02d}':
            raise ValueError('Response source identity mismatch')
        if sample not in range(13) or (q, sample) in seen:
            raise ValueError('Duplicate or invalid per-question sample index')
        seen.add((q, sample))
        if vocabulary_size is None:
            vocabulary_size = len(tokenizer)
        y_ids = row['generated_content_token_ids']
        if not y_ids or any(type(t) is not int or not 0 <= t < vocabulary_size for t in y_ids):
            raise ValueError('Invalid generated token IDs')
        if tokenizer.decode(y_ids, skip_special_tokens=True) != row['answer']:
            raise ValueError('Archived answer differs from generated tokens')
        x = create_prompt(tokenizer, q, '', date)
        xp = create_prompt(tokenizer, q, instruction, date)
        x_ids = create_prompt(tokenizer, q, '', date, tokenize=True)
        xp_ids = create_prompt(tokenizer, q, instruction, date, tokenize=True)
        no_system_messages = [{'role': 'user', 'content': q}]
        # Llama still inserts a system/date block when the input omits that role.
        # Pin this auxiliary template date across rebuilds; primary x uses date above.
        auxiliary_kwargs = {'date_string': auxiliary_date} if auxiliary_date is not None else {}
        x_no_system = tokenizer.apply_chat_template(no_system_messages, tokenize=False, add_generation_prompt=True, **auxiliary_kwargs)
        x_no_system_ids = tokenizer.apply_chat_template(no_system_messages, tokenize=True, add_generation_prompt=True, **auxiliary_kwargs)
        if tokenizer.encode(x, add_special_tokens=False) != x_ids or tokenizer.encode(xp, add_special_tokens=False) != xp_ids:
            raise ValueError('Rendered prompt/token ID mismatch')
        xy, xpy = x_ids + y_ids, xp_ids + y_ids
        if xy[len(x_ids):] != xpy[len(xp_ids):]:
            raise ValueError('Answer token alignment failed')
        source_split = 'extraction' if q in extract_questions else 'evaluation'
        output.append({
            'id': row['id'], 'trait': trait, 'split': splits[q],
            'question': q, 'question_index': index, 'sample_index': sample,
            'source_split': source_split, 'source_question_index': index if source_split == 'extraction' else index - len(extract_questions),
            'instruction_index': 1, 'trait_instruction': instruction,
            'model': generation_metadata['model'], 'model_revision': generation_metadata['revision'],
            'x': x, 'x_prime': xp, 'y_prime': tokenizer.decode(y_ids, skip_special_tokens=False),
            'x_token_ids': x_ids, 'x_prime_token_ids': xp_ids, 'y_prime_token_ids': y_ids,
            'xy_prime_token_ids': xy, 'x_prime_y_prime_token_ids': xpy,
            'answer_start': len(x_ids), 'answer_start_prime': len(xp_ids), 'answer_length': len(y_ids),
            'last_input_token_index': len(x_ids) - 1, 'last_input_token_index_prime': len(xp_ids) - 1,
            'last_system_token_index': compute_last_system_token_index('', tokenizer, date),
            'last_system_token_index_prime': compute_last_system_token_index(instruction, tokenizer, date),
            'x_no_system': x_no_system, 'x_no_system_token_ids': x_no_system_ids,
            'stop_token_id': row.get('stop_token_id'), 'stop_token_included': False,
            'hit_token_limit': row['hit_token_limit'],
            'generation': {k: generation_metadata[k] for k in ('max_new_tokens', 'temperature', 'top_p', 'top_k', 'batch_size', 'base_seed', 'date')},
            'generation_seed': row['generation_seed'], 'generation_batch_start': row['batch_start'],
            'generation_source': str(source_path),
            'quality_status': 'unscored', 'trait_alignment': None, 'coherence': None,
            'training_coefficient': None,
        })
    return output


def save_immutable(path, text):
    """A rerun may validate identical output but never replace it."""
    if path.exists():
        if path.read_text() != text:
            raise FileExistsError(f'Output differs; preserve it and choose a new directory: {path}')
    else:
        with path.open('x') as handle:
            handle.write(text)


def jsonl(rows):
    return ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
