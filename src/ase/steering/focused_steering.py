# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import dataclass
import json
import os
from typing import Literal, Optional

import einops
import numpy as np
import torch

from ase.model_introspection import get_hidden_size
from ase.steering.constant_steering import compute_steering_mask
from ase.steering.intervened_model import InterventionOutput, SteeringIntervention
from ase.steering.steering_base import (
    SteeredModelBase,
    SteeredModelConfig
)


@dataclass
class FocusedSteeredModelConfig(SteeredModelConfig):
    steering_rank: int = 1
    use_location_bias: bool = True
    dtype: torch.dtype = torch.float32
    location_activation_fn: Literal["relu", "sigmoid", "leaky_relu"] = "relu"
    use_steering_coeff_bias: bool = True
    steering_coeff_bias: Optional[float] = None  # if provided the bias will be fixed
    initial_steering_coeff_bias: Optional[float] = (
        None  # if provided the bias will be initialized to this value
    )
    regularization_coefficient: Optional[float] = None

    def to_dict(self):
        base_dict = super().to_dict()
        base_dict.update(
            {
                "steering_rank": self.steering_rank,
                "use_location_bias": self.use_location_bias,
                "dtype": str(self.dtype),
                "location_activation_fn": self.location_activation_fn,
                "use_steering_coeff_bias": self.use_steering_coeff_bias,
                "steering_coeff_bias": self.steering_coeff_bias,
                "initial_steering_coeff_bias": self.initial_steering_coeff_bias,
                "steering_location": self.steering_location,
                "regularization_coefficient": self.regularization_coefficient,
            }
        )
        return base_dict

    @classmethod
    def from_dict(cls, **kwargs):
        kwargs["dtype"] = getattr(
            torch, kwargs["dtype"].split(".")[-1]
        )  # Convert string back to torch.dtype
        if "steering_location" not in kwargs and "mask_input_tokens" in kwargs:
            # for backward compatibility
            mask_input_tokens = kwargs.pop("mask_input_tokens")
            kwargs["steering_location"] = (
                "question_and_answer" if not mask_input_tokens else "answer_only"
            )
        kwargs.pop("adjust_for_concept_presence", None)  # for backward compatibility
        kwargs.pop("project_steering_coeff", None)  # for backward compatibility
        instance = cls(**kwargs)
        return instance


@dataclass
class FocusedSteeringIntermediateResults:
    steering_coefficients: Optional[np.ndarray] = None
    location_fits: Optional[np.ndarray] = None


@dataclass
class FocusedSteeringOutputs(InterventionOutput):
    intermediate_results: Optional[FocusedSteeringIntermediateResults] = None


class FocusedSteeringModule(SteeringIntervention):

    config_cls = FocusedSteeredModelConfig

    def __init__(self, config: FocusedSteeredModelConfig, embed_dim: int):
        super().__init__()
        self.config = config
        if config.steering_rank == 1:
            self.steering_proj = torch.nn.Linear(
                embed_dim, 1, bias=False, dtype=config.dtype
            )
        elif config.steering_rank == 2:
            # A^T: R^d -> R^2; B: R^2 -> R^d. No bias keeps z = BA^T h_t.
            self.steering_down = torch.nn.Linear(
                embed_dim, 2, bias=False, dtype=config.dtype
            )
            self.steering_up = torch.nn.Linear(
                2, embed_dim, bias=False, dtype=config.dtype
            )
        else:
            raise ValueError("steering_rank must be 1 or 2")
        self.steering_location_fit_proj = torch.nn.Linear(
            embed_dim, 1, bias=config.use_location_bias, dtype=config.dtype
        )
        if self.config.use_steering_coeff_bias:
            # b_m in the equations
            if self.config.steering_coeff_bias is not None:
                self.steering_coeff_bias = torch.nn.Parameter(
                    torch.tensor([self.config.steering_coeff_bias], dtype=config.dtype),
                    requires_grad=False,
                )
            elif self.config.initial_steering_coeff_bias is not None:
                self.steering_coeff_bias = torch.nn.Parameter(
                    torch.tensor(
                        [self.config.initial_steering_coeff_bias], dtype=config.dtype
                    ),
                    requires_grad=True,
                )
            else:
                self.steering_coeff_bias = torch.nn.Parameter(
                    torch.zeros(1, dtype=config.dtype)
                )

        self.location_activation_fn = self._init_location_activation_fn()

    def _init_location_activation_fn(self):
        if self.config.location_activation_fn == "sigmoid":
            return torch.nn.Sigmoid()
        elif self.config.location_activation_fn == "relu":
            return torch.nn.ReLU()
        elif self.config.location_activation_fn == "leaky_relu":
            return torch.nn.LeakyReLU()
        else:
            raise ValueError(
                f"Unknown location activation function: {self.config.location_activation_fn}"
            )

    def forward(
        self,
        hidden_states,
        last_system_token_positions,
        last_input_token_positions,
        user_steering_coeffs,
        return_intermediate_results: bool = False,
    ) -> FocusedSteeringOutputs:
        user_steering_coeffs = user_steering_coeffs.reshape(-1, 1, 1)
        max_seq_len = hidden_states.shape[1]
        token_positions = (
            torch.arange(max_seq_len).unsqueeze(0).to(hidden_states.device)
        )

        is_generating = max_seq_len == 1

        steering_mask = compute_steering_mask(
            is_generating,
            token_positions,
            last_system_token_positions,
            last_input_token_positions,
            self.config.steering_location,
        )
        hidden_states_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(dtype=self.config.dtype)  # TODO: why detach?
        # Intuition: compute whether this is a good location to apply steering
        location_fit = self.location_activation_fn(
            self.steering_location_fit_proj(hidden_states)
        )  # shape: (batch_size, seq_length, 1)
        location_fit = torch.where(
            steering_mask, location_fit, torch.zeros_like(location_fit)
        )

        if self.config.use_steering_coeff_bias:
            desired_concept_presence = (
                user_steering_coeffs + self.steering_coeff_bias
            )  # shape: (batch_size, 1, 1)
        else:
            desired_concept_presence = user_steering_coeffs

        steering_coefficients = desired_concept_presence * location_fit

        # Mask out input tokens; at generation time the mask already covers the
        # single new token through location_fit.
        steering_coefficients = torch.where(
            steering_mask,
            steering_coefficients,
            torch.zeros_like(steering_coefficients),
        )
        if self.config.steering_rank == 1:
            steering_vector = self.steering_proj.weight.squeeze()
            steering_delta = einops.einsum(
                steering_coefficients.squeeze(-1),
                steering_vector,
                "batch seq, embed_dim -> batch seq embed_dim",
            )
        else:
            steering_delta = steering_coefficients * self.steering_up(
                self.steering_down(hidden_states)
            )
        new_hidden_states = hidden_states + steering_delta

        # During training we compute a regularization loss to encourage the location_fit to sum to at least 1 over the sequence
        reg_loss = None
        if not is_generating and self.config.regularization_coefficient is not None:
            location_fit_sum = torch.sum(location_fit, dim=1)  # shape: (batch_size, 1)
            reg_loss = (
                self.config.regularization_coefficient
                * torch.relu(1 - location_fit_sum).mean()
            )  # location_fit should sum to at least 1 over the sequence

        intermediate_results = None
        if return_intermediate_results:
            intermediate_results = FocusedSteeringIntermediateResults(
                steering_coefficients=steering_coefficients.squeeze(-1)
                .detach()
                .cpu()
                .numpy(),
                location_fits=location_fit.squeeze(-1).detach().cpu().numpy(),
            )

        return FocusedSteeringOutputs(
            unsteered_output=hidden_states,
            steered_output=new_hidden_states.to(dtype=hidden_states_dtype),
            regularization_loss=reg_loss,
            intermediate_results=intermediate_results,
        )

    def save(self, save_directory: str):
        try:
            os.makedirs(save_directory, exist_ok=False)
        except FileExistsError:
            raise FileExistsError(
                f"Directory {save_directory} already exists. Please provide a new directory to save the steering module."
            )
        torch.save(
            self.state_dict(), f"{save_directory}/focused_steering_module_state_dict.pt"
        )

    def load(
        self,
        config: FocusedSteeredModelConfig,
        load_directory: str,
        device: str = "cpu",
    ):
        self.config = config
        state_dict = torch.load(
            f"{load_directory}/focused_steering_module_state_dict.pt",
            map_location=device,
        )
        self.load_state_dict(state_dict, assign=True)


class FocusedSteeredModel(SteeredModelBase):
    config_cls = FocusedSteeredModelConfig

    def __init__(self, model, tokenizer, config: FocusedSteeredModelConfig):
        self.config = config
        super().__init__(model, tokenizer, config)

    def create_steering_module(self, layer_index: int) -> FocusedSteeringModule:
        embed_dim = get_hidden_size(self.model)
        return FocusedSteeringModule(self.config, embed_dim=embed_dim)

    def info_to_log_during_training(self):
        info = {}
        steering_modules = [
            intervention
            for _, intervention in self.intervened_model.layer_to_intervention.values()
        ]
        if self.config.use_steering_coeff_bias:
            biases = [
                module.steering_coeff_bias.detach().cpu().numpy()
                for module in steering_modules
            ]
            info["biases"] = [round(bias.item(), 4) for bias in biases]
        steering_vector_norms = [
            torch.norm(module.steering_proj.weight).item()
            if self.config.steering_rank == 1
            else torch.sqrt(torch.sum(
                (module.steering_up.weight.T @ module.steering_up.weight)
                * (module.steering_down.weight @ module.steering_down.weight.T)
            )).item()
            for module in steering_modules
        ]
        info["steering_vector_norms"] = [
            round(norm, 4) for norm in steering_vector_norms
        ]
        return info
