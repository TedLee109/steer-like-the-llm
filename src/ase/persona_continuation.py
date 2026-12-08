"""Token-preserving updates to truncated Persona triplets."""
from copy import deepcopy


def content_before_stop(tokens, stop_ids):
    for index, token in enumerate(tokens):
        if token in stop_ids:
            return tokens[:index], token
    return tokens, None


def extend_triplet(original, suffix, stop_id, total_budget, decode, provenance):
    if not original['hit_token_limit']:
        raise ValueError('Only truncated records may be extended')
    prefix = original['y_prime_token_ids']
    content = prefix + suffix
    if total_budget <= len(prefix) or len(content) > total_budget:
        raise ValueError('Invalid total answer budget')
    if stop_id is None and len(content) != total_budget:
        raise ValueError('No stop token before reaching the total budget')
    updated = deepcopy(original)
    updated.update({
        'y_prime_token_ids': content, 'y_prime': decode(content),
        'answer_length': len(content),
        'xy_prime_token_ids': original['x_token_ids'] + content,
        'x_prime_y_prime_token_ids': original['x_prime_token_ids'] + content,
        'stop_token_id': stop_id, 'hit_token_limit': stop_id is None,
        'generation': {**original['generation'], 'max_new_tokens': total_budget},
        'generation_source': provenance['artifact'],
        'continuation': {**provenance,
                         'original_answer_length': len(prefix),
                         'original_generation': deepcopy(original['generation']),
                         'initial_generation_source': original['generation_source'],
                         'max_additional_tokens': total_budget - len(prefix),
                         'max_total_answer_tokens': total_budget},
        'quality_status': 'unscored', 'trait_alignment': None,
        'coherence': None, 'training_coefficient': None,
    })
    return updated
