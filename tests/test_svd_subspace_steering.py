import tempfile
import unittest
from pathlib import Path

import torch

from ase.steering.svd_subspace_steering import SVDSubspaceConfig, SVDSubspaceModule


class SubspaceSteeringTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.config = SVDSubspaceConfig(layers=[0], rank=2, coefficient_hidden_size=5)
        self.basis = torch.linalg.qr(torch.randn(4, 2)).Q
        self.module = SVDSubspaceModule(self.config, 4, self.basis)
        self.h = torch.randn(2, 5, 4)

    def forward_module(self, h=None, alpha=None):
        return self.module(self.h if h is None else h, torch.tensor([0, 0]),
                           torch.tensor([2, 3]), torch.tensor([1., .5]) if alpha is None else alpha)

    def test_signed_span_and_legacy_boundary_mask(self):
        with torch.no_grad():
            self.module.coefficients[-1].bias.copy_(torch.tensor([-2., 3.]))
        result = self.forward_module()
        torch.testing.assert_close(result.steered_output[0, :2], self.h[0, :2], rtol=0, atol=0)
        torch.testing.assert_close(result.steered_output[1, :3], self.h[1, :3], rtol=0, atol=0)
        delta = result.steered_output - self.h
        torch.testing.assert_close(delta @ self.basis @ self.basis.T, delta, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(delta[0, 2], self.basis @ torch.tensor([-2., 3.]), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(delta[1, 3], .5 * delta[0, 2], atol=1e-6, rtol=1e-6)
        self.assertIsNone(result.regularization_loss)
        generated = self.forward_module(h=self.h[:, :1]).steered_output - self.h[:, :1]
        self.assertGreater(generated.abs().sum().item(), 0)
        zero = self.forward_module(alpha=torch.zeros(2))
        torch.testing.assert_close(zero.steered_output, self.h, rtol=0, atol=0)

    def test_identity_initialization_then_coefficients_learn_basis_frozen(self):
        torch.testing.assert_close(self.forward_module().steered_output, self.h, rtol=0, atol=0)
        self.assertNotIn('basis', dict(self.module.named_parameters()))
        original_basis = self.module.basis.clone()
        optimizer = torch.optim.AdamW(self.module.parameters(), lr=1e-3)
        target = self.h + torch.tensor([1., -1.]) @ self.basis.T
        for step in range(2):
            optimizer.zero_grad()
            loss = (self.forward_module().steered_output - target).square().mean()
            loss.backward()
            self.assertIsNone(self.module.basis.grad)
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in self.module.parameters()))
            self.assertGreater(self.module.coefficients[-1].weight.grad.norm().item(), 0)
            if step == 1:
                self.assertGreater(self.module.coefficients[0].weight.grad.norm().item(), 0)
            optimizer.step()
        torch.testing.assert_close(self.module.basis, original_basis, rtol=0, atol=0)

    def test_roundtrip_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'checkpoint')
            self.module.save(path)
            other = SVDSubspaceModule(SVDSubspaceConfig.from_dict(**self.config.to_dict()), 4)
            other.load(self.config, path)
            self.assertEqual(set(other.state_dict()), set(self.module.state_dict()))
            for name, value in other.state_dict().items():
                torch.testing.assert_close(value, self.module.state_dict()[name], rtol=0, atol=0)
            with self.assertRaises(FileExistsError):
                self.module.save(path)

    def test_rejects_nonorthogonal_basis(self):
        with self.assertRaises(ValueError):
            SVDSubspaceModule(self.config, 4, torch.ones(4, 2))


if __name__ == '__main__':
    unittest.main()
