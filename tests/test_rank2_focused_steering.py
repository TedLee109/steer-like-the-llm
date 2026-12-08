import unittest

import torch

from ase.steering.focused_steering import (
    FocusedSteeredModelConfig,
    FocusedSteeringModule,
)


class Rank2FocusedSteeringTest(unittest.TestCase):
    def test_rank1_still_adds_constant_vector(self):
        config = FocusedSteeredModelConfig(
            layers=[0], device="cpu", steering_rank=1,
            steering_location="answer_only", use_location_bias=True,
            use_steering_coeff_bias=False, regularization_coefficient=None,
        )
        module = FocusedSteeringModule(config, embed_dim=3)
        with torch.no_grad():
            module.steering_proj.weight.copy_(torch.tensor([[1., 2., 3.]]))
            module.steering_location_fit_proj.weight.zero_()
            module.steering_location_fit_proj.bias.fill_(1.)
        h = torch.ones((1, 3, 3))
        out = module(h, torch.tensor([0]), torch.tensor([1]), torch.tensor([0.5])).steered_output
        expected = h.clone()
        expected[:, 1:, :] += torch.tensor([0.5, 1., 1.5])
        torch.testing.assert_close(out, expected)

    def test_rank2_matches_matrix_formula_and_preserves_prompt_tokens(self):
        config = FocusedSteeredModelConfig(
            layers=[0], device="cpu", steering_rank=2,
            steering_location="answer_only", use_location_bias=True,
            use_steering_coeff_bias=False, regularization_coefficient=None,
        )
        module = FocusedSteeringModule(config, embed_dim=3)
        with torch.no_grad():
            module.steering_down.weight.copy_(torch.tensor([[1., 0., 0.], [0., 1., 0.]]))
            module.steering_up.weight.copy_(torch.tensor([[1., 0.], [0., 2.], [1., 1.]]))
            module.steering_location_fit_proj.weight.zero_()
            module.steering_location_fit_proj.bias.fill_(1.)

        h = torch.tensor([[[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]]], requires_grad=True)
        out = module(
            h, torch.tensor([0]), torch.tensor([1]), torch.tensor([0.5])
        ).steered_output
        expected = h.detach().clone()
        expected[:, 1:, :] += 0.5 * (h.detach()[:, 1:, :] @ module.steering_down.weight.T) @ module.steering_up.weight.T
        torch.testing.assert_close(out, expected)
        out.sum().backward()
        self.assertIsNotNone(module.steering_down.weight.grad)
        self.assertIsNotNone(module.steering_up.weight.grad)


if __name__ == "__main__":
    unittest.main()
