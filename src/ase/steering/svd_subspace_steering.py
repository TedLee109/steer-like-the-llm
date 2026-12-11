"""Frozen train-SVD output subspace with a signed nonlinear coefficient network.

No location-fit gate, coefficient offset, or gate regularization. The existing
answer-only boundary includes the final prompt position for first-token logits.
"""
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from ase.model_introspection import get_hidden_size
from ase.steering.constant_steering import compute_steering_mask
from ase.steering.intervened_model import InterventionOutput, SteeringIntervention
from ase.steering.steering_base import SteeredModelBase, SteeredModelConfig


@dataclass
class SVDSubspaceConfig(SteeredModelConfig):
    rank: int = 256
    coefficient_hidden_size: int = 256
    dtype: torch.dtype = torch.float32

    def to_dict(self):
        return {**super().to_dict(), 'rank': self.rank,
                'coefficient_hidden_size': self.coefficient_hidden_size, 'dtype': str(self.dtype)}

    @classmethod
    def from_dict(cls, **kwargs):
        kwargs['dtype'] = getattr(torch, kwargs['dtype'].split('.')[-1])
        return cls(**kwargs)


class SVDSubspaceModule(SteeringIntervention):
    config_cls = SVDSubspaceConfig

    def __init__(self, config, embed_dim, basis=None):
        super().__init__()
        if not 1 <= config.rank <= embed_dim or config.coefficient_hidden_size < 1:
            raise ValueError('Invalid rank or coefficient hidden size')
        self.config = config
        # Identity is only a load-time placeholder. Preparation supplies train V_k.
        basis = torch.eye(embed_dim, config.rank) if basis is None else basis.detach().clone()
        if basis.shape != (embed_dim, config.rank) or not torch.isfinite(basis).all():
            raise ValueError('Invalid basis shape or values')
        gram = basis.double().T @ basis.double()
        if not torch.allclose(gram, torch.eye(config.rank, device=gram.device, dtype=gram.dtype), atol=1e-5, rtol=1e-5):
            raise ValueError('Basis must be orthonormal')
        self.register_buffer('basis', basis.to(dtype=config.dtype))
        self.coefficients = nn.Sequential(
            nn.Linear(embed_dim, config.coefficient_hidden_size, dtype=config.dtype),
            nn.ReLU(),
            nn.Linear(config.coefficient_hidden_size, config.rank, dtype=config.dtype),
        )
        # Exact identity intervention initially. W1 gets its first nonzero gradient
        # after W2's first update; W2 is the unbounded, signed output projection.
        nn.init.zeros_(self.coefficients[-1].weight)
        nn.init.zeros_(self.coefficients[-1].bias)

    def forward(self, hidden_states, last_system_token_positions, last_input_token_positions,
                user_steering_coeffs, return_intermediate_results=False):
        original = hidden_states
        h = original.to(dtype=self.config.dtype)
        positions = torch.arange(h.shape[1], device=h.device)[None, :]
        mask = compute_steering_mask(h.shape[1] == 1, positions, last_system_token_positions,
                                     last_input_token_positions, self.config.steering_location)
        coefficients = self.coefficients(h)
        delta = (coefficients @ self.basis.T) * user_steering_coeffs.reshape(-1, 1, 1)
        delta = torch.where(mask, delta, torch.zeros_like(delta))
        return InterventionOutput(unsteered_output=original,
                                  steered_output=(h + delta).to(original.dtype))

    def save(self, save_directory):
        path = Path(save_directory)
        path.mkdir(parents=True, exist_ok=False)
        torch.save(self.state_dict(), path / 'svd_subspace_state_dict.pt')

    def load(self, config, save_directory, device='cpu'):
        self.config = config
        self.load_state_dict(torch.load(Path(save_directory) / 'svd_subspace_state_dict.pt',
                                       map_location=device, weights_only=True), assign=True)


class SVDSubspaceSteeredModel(SteeredModelBase):
    config_cls = SVDSubspaceConfig

    def __init__(self, model, tokenizer, config, basis=None):
        self._initial_basis = basis
        super().__init__(model, tokenizer, config)
        self._initial_basis = None

    def create_steering_module(self, layer_index):
        basis = self._initial_basis
        if isinstance(basis, dict):
            basis = basis[layer_index]
        return SVDSubspaceModule(self.config, get_hidden_size(self.model), basis)
