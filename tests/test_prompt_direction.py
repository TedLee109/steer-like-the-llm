import unittest

import torch

from experiments.persona_vectors.prompt_direction import spectrum


class PromptDirectionSpectrumTest(unittest.TestCase):
    def test_uncentered_energy_keeps_common_shift(self):
        # The common x shift has 90% of energy; centering would erase it.
        result = spectrum(torch.tensor([[3., 1.], [3., -1.]]))
        self.assertAlmostEqual(result['rank1_energy'], .9, places=6)
        self.assertAlmostEqual(result['rank2_energy'], 1., places=6)

    def test_signed_direction_and_question_bootstrap(self):
        fit = torch.tensor([[1., 0.], [-2., 0.]])
        groups = [torch.tensor([[3., 0.]]), torch.tensor([[-4., 0.]])]
        result = spectrum(fit, torch.cat(groups), groups)
        self.assertAlmostEqual(result['heldout_rank1_energy'], 1.)
        for value in result['heldout_question_bootstrap_95pct']:
            self.assertAlmostEqual(value, 1.)


if __name__ == '__main__':
    unittest.main()
