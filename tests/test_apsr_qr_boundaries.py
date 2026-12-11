"""Check QR intervention and imitation include question tokens and exclude system."""
import unittest
import torch
from ase.steering.focused_steering import FocusedSteeredModelConfig, FocusedSteeringModule
from ase.steering.steering_base import mse_on_aligned_activations


class QRBoundaryTests(unittest.TestCase):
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

    def test_question_response_and_cached_generation(self):
        config = FocusedSteeredModelConfig(
            layers=list(range(28)), steering_rank=1, device='cpu',
            steering_location='question_and_answer', use_location_bias=True,
            use_steering_coeff_bias=False, regularization_coefficient=.1)
        module = FocusedSteeringModule(config, 3)
        with torch.no_grad():
            module.steering_proj.weight.fill_(2.)
            module.steering_location_fit_proj.weight.zero_()
            module.steering_location_fit_proj.bias.fill_(1.)
        h = torch.zeros(1, 7, 3)
        def run(h, alpha):
            return module(h, torch.tensor([2]), torch.tensor([5]), torch.tensor([alpha]))
        out = run(h, 1.).steered_output
        self.assertTrue(torch.equal(out[:, :2], h[:, :2]))
        self.assertTrue(torch.equal(out[:, 2:], torch.full_like(out[:, 2:], 2.)))
        self.assertTrue(torch.equal(run(h, 0.).steered_output, h))
        self.assertTrue(torch.equal(run(h[:, :1], 1.).steered_output, torch.full_like(h[:, :1], 2.)))

    def test_qr_alignment_with_different_system_lengths(self):
        a, b = torch.zeros(1, 7, 3), torch.zeros(1, 10, 3)
        # Question-only discrepancy: QR loss sees it, response-only loss does not.
        b[:, 5:8] = 2.
        qr, _ = mse_on_aligned_activations(
            [a] * 28, torch.tensor([2]), torch.tensor([6]),
            [b] * 28, torch.tensor([5]), torch.tensor([9]))
        response, _ = mse_on_aligned_activations(
            [a] * 28, torch.tensor([5]), torch.tensor([6]),
            [b] * 28, torch.tensor([8]), torch.tensor([9]))
        self.assertAlmostEqual(qr.item(), 28 * 12 / 5, places=4)
        self.assertEqual(response.item(), 0.)


if __name__ == '__main__':
    unittest.main()
