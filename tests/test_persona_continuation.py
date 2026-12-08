import unittest
from copy import deepcopy

from ase.persona_continuation import content_before_stop, extend_triplet


class PersonaContinuationTest(unittest.TestCase):
    def original(self):
        return {'hit_token_limit': True, 'y_prime_token_ids': [10, 11, 12],
                'x_token_ids': [1], 'x_prime_token_ids': [1, 2],
                'generation': {'max_new_tokens': 3}, 'generation_source': 'old.jsonl'}

    def test_stop_and_padding_are_excluded(self):
        self.assertEqual(content_before_stop([20, 21, 99, 99], {99}), ([20, 21], 99))
        self.assertEqual(content_before_stop([20, 21], {99}), ([20, 21], None))

    def test_prefix_preserved_without_mutating_parent(self):
        old = self.original()
        copy = deepcopy(old)
        new = extend_triplet(old, [13], 99, 5, str, {'artifact': 'new.json'})
        self.assertEqual(old, copy)
        self.assertEqual(new['y_prime_token_ids'], [10, 11, 12, 13])
        self.assertEqual(new['xy_prime_token_ids'], [1, 10, 11, 12, 13])
        self.assertEqual(new['x_prime_y_prime_token_ids'], [1, 2, 10, 11, 12, 13])
        self.assertFalse(new['hit_token_limit'])

    def test_budget_and_immediate_stop(self):
        new = extend_triplet(self.original(), [13, 14], None, 5, str, {'artifact': 'new.json'})
        self.assertTrue(new['hit_token_limit'])
        new = extend_triplet(self.original(), [], 99, 5, str, {'artifact': 'new.json'})
        self.assertFalse(new['hit_token_limit'])
        with self.assertRaisesRegex(ValueError, 'No stop'):
            extend_triplet(self.original(), [], None, 5, str, {'artifact': 'new.json'})


if __name__ == '__main__':
    unittest.main()
