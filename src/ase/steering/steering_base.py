# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import abc
import copy
import json
import os

import pandas as pd
from ase.model_introspection import get_block_output_template

from dataclasses import dataclass, field
from typing import Literal, Optional
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizer, get_scheduler
from ase.steering.intervened_model import _BaseModelWithGenerate, IntervenedModel, IntervenedModelOutputs, InterventionOutput, SteeringIntervention
from ase.tokenization_utils import get_sequence_boundaries

from tqdm.auto import tqdm
import re

@dataclass
class PromptSteeringImitationData:
    inputs: list[str]
    last_system_token_positions: list[int]
    last_input_token_positions: list[int]
    user_steering_coeffs: list[float]
    # TODO: refactor to remove dataframes
    df_positive_examples: pd.DataFrame
    df_negative_examples: pd.DataFrame
    inputs_prompt_steered: Optional[list[str]] = None
    last_system_token_positions_prompt_steered: Optional[list[int]] = None
    last_input_token_positions_prompt_steered: Optional[list[int]] = None
    labels: Optional[list[bool]] = None  # optional provide a label mask for logging positive and negative examples separately

PSRObjective = Literal["loglikelihood", "prompt_steering_imitation", "combined"]
@dataclass
class LossSpecification:
    objective: PSRObjective = "loglikelihood"
    normalize_psi_loss: bool = False # whether normalize the psi loss before training to 1 (easier to balance with loglikelihood loss and use a similar learning rate for different datasets)
    average_psi_before_training: Optional[float] = None # if present and normalize_psi_loss = True, this value will be used to normalize the psi loss before training
    lambda_psi: float = 1.0 # when using combined objective this is the weight for the psi loss; loglikelihood loss weight is 1
    layers_to_imitate: Literal["all", "steered_only"] = "all"
    loss_on_response_only: bool = False  # whether to compute the loss only on the response part of the sequence (after last input token position)
    
    
@dataclass
class SteeringTrainingArguments:
    batch_size: int = 1
    epochs: int = 3
    learning_rate: float = 1e-3
    gradient_accumulation_steps: int = 1
    convergence_threshold: float = 0.001
    weight_decay: float = 0.0001
    max_gradient_norm: Optional[float] = None
    data_shuffle_seed: int = 123
    loss_specification: LossSpecification = field(default_factory=LossSpecification)
    checkpoint_epochs: tuple[int, ...] = ()


@dataclass
class SteeringModuleOutputs:
    steered_output: torch.Tensor|np.ndarray
    regularization_loss: Optional[torch.Tensor] = None
    intermediate_results: Optional[dict] = None
    
    
    def numpy(self):
        if isinstance(self.steered_output, np.ndarray):
            return self
        return SteeringModuleOutputs(
            steered_output=self.steered_output.detach().cpu().numpy(),
            intermediate_results=self.intermediate_results,
            regularization_loss=self.regularization_loss,
        )


@dataclass
class SteeredModelConfig:
    layers: list[int] 
    device: str = "cpu"
    steering_location: Literal["question_and_answer", "answer_only"] = "answer_only"

    def to_dict(self):
        return {
            "layers": self.layers,
            "device": self.device,
            "steering_location": self.steering_location
        }


class SteeredModelBase(abc.ABC):

    def __init__(self, model: _BaseModelWithGenerate, tokenizer: PreTrainedTokenizer, config: SteeredModelConfig):
        self.model = model
        self.tokenizer = copy.deepcopy(tokenizer)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.padding_side = "left" # with right padding we can't predict in batches
        self.config = config
        self._training_stats = None
        self.layer_to_intervention: dict[int, tuple[str, SteeringIntervention]] = self.create_probe_interventions()
        self.intervened_model = IntervenedModel(self.model, self.tokenizer, self.layer_to_intervention)
        self.save_directory = None

    def create_probe_interventions(self):
        layer_to_intervention = {}
        for i, l in enumerate(self.config.layers):
            component_template = get_block_output_template(self.model)
            for l in self.config.layers:
                module_name = component_template.format(layer=l)
                layer_to_intervention[l] = module_name,  self.create_steering_module(l)
        return layer_to_intervention

    @abc.abstractmethod
    def create_steering_module(self, layer_index: int) -> SteeringIntervention:
        pass

    def info_to_log_during_training(self) -> dict:
        """ 
        This function will be called periodically during training to log additional info.
        Override in subclasses to provide custom info.
        """
        return {}


    def generate(self, texts: list[str], last_system_token_positions: list[int], last_input_token_positions: list[int], user_steering_coeffs: list[float], batch_size=1, **kwargs):

        with torch.no_grad():
            dataset = SteeringDataset(texts, last_system_token_positions, last_input_token_positions, user_steering_coeffs, self.tokenizer, padding_side=self.padding_side)
            dataloader = DataLoader(
                dataset, 
                batch_size=batch_size,
                shuffle=False,
                collate_fn=dataset.collate_fn
            )

            generated_output_texts = []
            progress_bar = tqdm(total=len(dataloader), desc="Generating texts")
            for batch_inputs in dataloader:
                batch_inputs = batch_inputs.to(self.config.device)

                max_seq_len = batch_inputs["input_ids"].shape[1]
              
                output_ids = self.intervened_model.generate(
                    batch_inputs,
                    batch_inputs.pop("last_system_token_positions"),
                    batch_inputs.pop("last_input_token_positions"),
                    batch_inputs.pop("user_steering_coeffs"),
                    generation_kwargs=kwargs
                )
                for output_ids in output_ids:
                    output = {
                        "response": self.tokenizer.decode(output_ids[max_seq_len:], skip_special_tokens=False).split(self.tokenizer.eos_token)[0],
                        "response_cleaned": self.tokenizer.decode(output_ids[max_seq_len:], skip_special_tokens=True)
                    }
                    
                    generated_output_texts.append(output)
                
                # Clear memory after each batch to prevent accumulation
                del output_ids, batch_inputs
                torch.cuda.empty_cache()
                progress_bar.update(1)


        progress_bar.close()
        return generated_output_texts

    def to(self, device, move_model: bool = True):
        self.intervened_model.to(device, move_model=move_model)
        return self
    
    def eval(self):
        self.model.eval()
        self.intervened_model.eval()
        
    def train(self):
        self.model.train()
        self.intervened_model.train()

    @property
    def training_stats(self):
        if self._training_stats is None:
            raise ValueError("Estimator is not fitted")
        return self._training_stats

    def fit(
        self,
        data: PromptSteeringImitationData,
        training_args: SteeringTrainingArguments = SteeringTrainingArguments(),
        checkpoint_dir_prefix: Optional[str] = None,
    ):
        # The base LLM is fixed during activation steering. Keeping its weights
        # trainable builds unnecessary parameter gradients and exhausts 11 GiB GPUs.
        self.model.requires_grad_(False)
        self.train()
        model_was_training = self.model.training
        def save_epoch_checkpoint(epoch, losses, optimizer, lr_scheduler):
            if epoch not in training_args.checkpoint_epochs:
                return
            if checkpoint_dir_prefix is None:
                raise ValueError("checkpoint_dir_prefix is required when checkpoint_epochs is set")
            checkpoint_dir = f"{checkpoint_dir_prefix}_epoch_{epoch}"
            self.save(checkpoint_dir)
            torch.save(
                {
                    "completed_epochs": epoch,
                    "losses": losses,
                    "optimizer": optimizer.state_dict(),
                    "lr_scheduler": lr_scheduler.state_dict(),
                    "torch_rng_state": torch.get_rng_state(),
                },
                os.path.join(checkpoint_dir, "training_state.pt"),
            )
            print(f"Saved epoch {epoch} checkpoint: {checkpoint_dir}", flush=True)
        stats = train_steering_modules(
            data,
            self.intervened_model,
            self.tokenizer,
            training_args,
            self.config.layers,
            padding_side=self.padding_side,
            logging_hook=self.info_to_log_during_training,
            loss_specification=training_args.loss_specification,
            steering_location=self.config.steering_location,
            epoch_end_callback=save_epoch_checkpoint,
        )
        
        self._training_stats = stats
        self.eval()
        if model_was_training:
            self.model.train()
        return self

    def predict(
        self,
        data: PromptSteeringImitationData,
        batch_size=1,
        return_intermediate_results: bool = False,
        loss_specification: LossSpecification = LossSpecification(),
    ):
        self.to(self.config.device)
        self.eval()
    
        dataset = create_dataset(
            data,
            self.tokenizer,
            padding_side=self.padding_side,
            objective=loss_specification.objective,
        )
        dataloader = DataLoader(
            dataset, 
            batch_size=batch_size,
            shuffle=False,
            collate_fn=dataset.collate_fn
        )
        batch_losses = []
        intermediate_results = []
        batch_psi_losses = []
        with torch.no_grad():
            
            pbar = tqdm(total=len(dataloader), desc="inference")
            for batch_inputs in dataloader:
                outputs = forward_pass(
                    self.intervened_model,
                    batch_inputs,
                    self.config.device,
                    self.config.layers,
                    return_intermediate_results=return_intermediate_results,
                    loss_specification=loss_specification,
                    steering_location=self.config.steering_location,
                )
                if outputs.psi_loss is not None:
                    batch_psi_losses.append(outputs.psi_loss.cpu().item())
                batch_losses.append(outputs.loss.cpu().item())
                if return_intermediate_results:
                    intermediate_results.append(outputs.intervention_outputs)
                pbar.update(1)
                pbar.set_postfix({"loss": round(np.array(batch_losses[-100 // batch_size:]).mean(), 5)})
            pbar.close()
        intermediate_results = intermediate_results if return_intermediate_results else None 
        average_psi_loss = torch.tensor(batch_psi_losses).mean().item() if batch_psi_losses else None
        return batch_losses, torch.tensor(batch_losses).mean().item(), intermediate_results, average_psi_loss

    def save(self, save_directory: str):
        try:
            os.makedirs(save_directory, exist_ok=False)
        except FileExistsError:
            raise FileExistsError(f"Directory {save_directory} already exists. Please provide a new directory to save the steered model.")
        with open(f"{save_directory}/steered_model_config.json", "w") as f:
            json.dump(self.config.to_dict(), f)
        for layer, (_, intervention) in self.layer_to_intervention.items():
            layer_dir = f"{save_directory}/intervention_layer_{layer}"
            intervention.save(layer_dir)

    @classmethod
    def load(cls, model, tokenizer: PreTrainedTokenizer, save_directory: str, device: str = "cpu"):
        if model.device != device:
            model = model.to(device)
        with open(f"{save_directory}/steered_model_config.json", "r") as f:
            config_dict = json.load(f)
        config = cls.config_cls.from_dict(**config_dict) # type: ignore
        config.device = device  # load to specified device
        steered_model: SteeredModelBase = cls(model, tokenizer, config)
        for layer, (_, intervention) in steered_model.layer_to_intervention.items():
            layer_dir = f"{save_directory}/intervention_layer_{layer}"
            intervention.load(steered_model.config, layer_dir, device=device)
        steered_model.save_directory = save_directory
        return steered_model


class SteeringDataset(Dataset):
    def __init__(self, texts: list[str], last_system_token_positions: list[int], last_input_token_positions: list[int], user_steering_coeffs: list[float], tokenizer: PreTrainedTokenizer, padding_side: Optional[str] = None):
        self.texts = texts
        self.last_system_token_positions = last_system_token_positions
        self.last_input_token_positions = last_input_token_positions
        self.user_steering_coeffs = torch.tensor(user_steering_coeffs, dtype=torch.float32)
        self.tokenizer = tokenizer
        self.padding_side = padding_side

    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        return self.texts[idx], self.last_system_token_positions[idx], self.last_input_token_positions[idx], self.user_steering_coeffs[idx]
    
    def collate_fn(self, batch):
        texts, last_system_token_positions, last_input_token_positions, user_steering_coeffs = zip(*batch)
        encoded_inputs = encode_texts(texts, self.tokenizer, add_special_tokens=False, padding_side=self.padding_side)
        last_system_token_positions = torch.tensor(last_system_token_positions, dtype=encoded_inputs["input_ids"].dtype).to(encoded_inputs["input_ids"].device)
        last_input_token_positions = torch.tensor(last_input_token_positions, dtype=encoded_inputs["input_ids"].dtype).to(encoded_inputs["input_ids"].device)
        # Adjust last input token positions based on padding
        start_idxs, _end_idxs, _seq_lens = get_sequence_boundaries(attention_mask=encoded_inputs["attention_mask"])
        last_system_token_positions = last_system_token_positions + start_idxs
        last_input_token_positions = last_input_token_positions + start_idxs
        
        max_seq_len = encoded_inputs["input_ids"].shape[1]
        token_positions = torch.arange(max_seq_len).unsqueeze(0).to(encoded_inputs["input_ids"].device)
        ignore_labels = torch.tensor(-100, dtype=encoded_inputs["input_ids"].dtype).to(encoded_inputs["input_ids"].device)
        labels = torch.where(
            token_positions >= last_input_token_positions.unsqueeze(1),
            encoded_inputs["input_ids"],
            ignore_labels
        )
        encoded_inputs["labels"] = labels
        encoded_inputs["last_system_token_positions"] = last_system_token_positions
        encoded_inputs["last_input_token_positions"] = last_input_token_positions
        encoded_inputs["user_steering_coeffs"] = torch.tensor(user_steering_coeffs, device=encoded_inputs["input_ids"].device)
        return encoded_inputs


def encode_texts(texts, tokenizer: PreTrainedTokenizer, add_special_tokens: bool, padding_side: Optional[str] = None):
    if tokenizer.pad_token is None:
        tokenizer = copy.deepcopy(tokenizer)
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {}
    if padding_side:
        kwargs['padding_side'] = padding_side
    if tokenizer.model_max_length and tokenizer.model_max_length < 1e6:  # to avoid 'int too big to convert'
        kwargs['max_length'] = tokenizer.model_max_length
        kwargs['truncation'] = True
    encoded = tokenizer(
        list(texts), 
        return_tensors="pt", 
        padding=True, 
        add_special_tokens=add_special_tokens,
        **kwargs)
    return encoded

def create_dataset(
    data: PromptSteeringImitationData,
    tokenizer: PreTrainedTokenizer, 
    padding_side: Optional[str] = None,
    objective: PSRObjective = "loglikelihood",
    ):
    if objective == "loglikelihood":
        dataset = SteeringDataset(
            data.inputs,
            data.last_system_token_positions,
            data.last_input_token_positions,
            data.user_steering_coeffs,
            tokenizer,
            padding_side=padding_side,
        )
    elif objective == "prompt_steering_imitation" or objective == "combined":
        if any(v is None for v in [data.inputs_prompt_steered, data.last_system_token_positions_prompt_steered, data.last_input_token_positions_prompt_steered]):
            raise ValueError("For prompt_steering_imitation objective, prompt-steered data must be provided.")

        dataset = PromptSteeringImitationDataset(
            data,
            tokenizer,
            padding_side=padding_side,
        )
    return dataset

def train_steering_modules(
    data: PromptSteeringImitationData,
    intervened_model: IntervenedModel, 
    tokenizer, 
    training_args: SteeringTrainingArguments, 
    layers: list[int], 
    padding_side: Optional[str] = None,
    logging_hook = None,
    steering_location: Literal["question_and_answer", "answer_only"] = "answer_only",
    loss_specification: LossSpecification = LossSpecification(),
    epoch_end_callback = None,
    ):
    """
    Train steering modules on text inputs with binary labels.

    Args:
        data: PromptSteeringImitationData
        model: Intervenable model with probes
        tokenizer: Tokenizer for the model
        training_args: Training arguments
        layers: List of layer indices to train steering modules on
        padding_side: Padding side for tokenizer
        logging_hook: Optional logging hook function
        steering_location: Location to apply steering
        loss_specification: Specification of the loss to use during training
    Returns:
        training metrics
    """
    # Create dataset and dataloader
    dataset = create_dataset(
        data,
        tokenizer,
        padding_side=padding_side,
        objective=loss_specification.objective,
    )
    g1 = torch.Generator().manual_seed(training_args.data_shuffle_seed)

    dataloader = DataLoader(
        dataset, 
        batch_size=training_args.batch_size, 
        shuffle=True, 
        generator=g1,
        collate_fn=dataset.collate_fn
    )

    # Training setup
    epochs = training_args.epochs
    total_steps = epochs * len(dataloader)

    optimizer = optim.AdamW(intervened_model.parameters(), lr=training_args.learning_rate, weight_decay=training_args.weight_decay)
    lr_scheduler = get_scheduler(
        "linear", 
        optimizer=optimizer,
        num_warmup_steps=0, num_training_steps=total_steps
    )

    # Training loop
    epoch_losses = []
    training_info = {}
    progress_bar = tqdm(total=total_steps, desc="Training")
    converged = False
    step_idx = 0
    for epoch in range(epochs):
        if converged:
            break
        losses = []
        # reset optimizer
        optimizer.zero_grad()
        for batch_idx, batch_inputs in enumerate(dataloader):
            outputs = forward_pass(intervened_model, batch_inputs, intervened_model.model.device, layers, steering_location=steering_location, loss_specification=loss_specification)
            loss = outputs.loss
            for layer_output in outputs.intervention_outputs.values():
                if layer_output.regularization_loss is not None:
                    loss += layer_output.regularization_loss

            losses.append(loss.item())
            loss = loss/training_args.gradient_accumulation_steps
            loss.backward()
            is_last_batch_in_epoch = (batch_idx == len(dataloader) - 1)
            accumulation_step = (batch_idx + 1) % training_args.gradient_accumulation_steps == 0
            if accumulation_step or is_last_batch_in_epoch:
                if training_args.max_gradient_norm:
                    torch.nn.utils.clip_grad_norm_(intervened_model.parameters(), training_args.max_gradient_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                step_idx += 1
            if (step_idx - 1) % 50 == 0:  # update postfix every 50 steps
                training_info = {
                    "epoch": f"{epoch+1}/{epochs}", 
                    "loss": round(np.array(losses[-100 // training_args.batch_size:]).mean(), 5), 
                    "lr": lr_scheduler.get_last_lr()[0]}
                if logging_hook:
                    training_info.update(logging_hook())
            progress_bar.set_postfix(training_info)
            progress_bar.update(1)

        epoch_loss = np.mean(losses)
        if epoch_loss < training_args.convergence_threshold:
            converged = True
        epoch_losses.append(epoch_loss)
        if epoch_end_callback is not None:
            epoch_end_callback(epoch + 1, list(epoch_losses), optimizer, lr_scheduler)
    progress_bar.close()
    return {"losses": epoch_losses}


class PromptSteeringImitationDataset(Dataset):
    def __init__(self, prompt_steering_data: PromptSteeringImitationData, tokenizer: PreTrainedTokenizer, padding_side: Optional[str] = None):
        self.texts = prompt_steering_data.inputs
        self.last_system_token_positions = prompt_steering_data.last_system_token_positions
        self.last_input_token_positions = prompt_steering_data.last_input_token_positions

        self.texts_prompt_steered = prompt_steering_data.inputs_prompt_steered
        self.last_system_token_positions_prompt_steered = prompt_steering_data.last_system_token_positions_prompt_steered
        self.last_input_token_positions_prompt_steered = prompt_steering_data.last_input_token_positions_prompt_steered

        self.user_steering_coeffs = torch.tensor(prompt_steering_data.user_steering_coeffs, dtype=torch.float32)
        self.tokenizer = tokenizer
        self.padding_side = padding_side

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return (
            self.texts[idx],
            self.last_system_token_positions[idx],
            self.last_input_token_positions[idx],
            self.texts_prompt_steered[idx],
            self.last_system_token_positions_prompt_steered[idx],
            self.last_input_token_positions_prompt_steered[idx],
            self.user_steering_coeffs[idx],
        )

    def collate_fn(self, batch):
        (
            texts,
            last_system_token_positions,
            last_input_token_positions,
            texts_prompt_steered,
            last_system_token_positions_prompt_steered,
            last_input_token_positions_prompt_steered,
            user_steering_coeffs,
        ) = zip(*batch)
        
        encoded_inputs = self._encode_inputs(
            texts,
            last_system_token_positions,
            last_input_token_positions
        )
        encoded_inputs_prompt_steered = self._encode_inputs(
            texts_prompt_steered,
            last_system_token_positions_prompt_steered,
            last_input_token_positions_prompt_steered
        )    
        encoded_inputs["user_steering_coeffs"] = torch.tensor(user_steering_coeffs, device=encoded_inputs["input_ids"].device)
        return encoded_inputs_prompt_steered, encoded_inputs
    
    def _encode_inputs(self, texts, last_system_token_positions, last_input_token_positions):
        encoded_inputs = encode_texts(
            texts,
            self.tokenizer,
            add_special_tokens=False,
            padding_side=self.padding_side,
        )
        input_ids : torch.Tensor = encoded_inputs["input_ids"] # type: ignore

        last_system_token_positions = torch.tensor(last_system_token_positions, dtype=input_ids.dtype).to(input_ids.device)
        last_input_token_positions = torch.tensor(last_input_token_positions, dtype=input_ids.dtype).to(input_ids.device)
        
        # Adjust last input token positions based on padding
        start_idxs, _end_idxs, _seq_lens = get_sequence_boundaries(attention_mask=encoded_inputs["attention_mask"])
        last_system_token_positions = last_system_token_positions + start_idxs
        last_input_token_positions = last_input_token_positions + start_idxs
        max_seq_len = input_ids.shape[1] 
        token_positions = torch.arange(max_seq_len).unsqueeze(0).to(input_ids.device) # type: ignore
        ignore_labels = torch.tensor(-100, dtype=input_ids.dtype).to(input_ids.device)
        labels = torch.where(
            token_positions >= last_input_token_positions.unsqueeze(1),
            input_ids,
            ignore_labels
        )
        encoded_inputs["labels"] = labels
        encoded_inputs["last_system_token_positions"] = last_system_token_positions
        encoded_inputs["last_input_token_positions"] = last_input_token_positions
        return encoded_inputs

def mse_on_aligned_activations(activations1, segment_start_idxs_1, segment_end_idxs_1, activations2, segment_start_idxs_2, segment_end_idxs_2):
    # Sanity check:
    len1 = segment_end_idxs_1 - segment_start_idxs_1 + 1
    len2 = segment_end_idxs_2 - segment_start_idxs_2 + 1
    
    B, S1, D = activations1[0].shape
    _B2, S2, _D2 = activations2[0].shape
    assert torch.all(len1 == len2), "Segment lengths must match per batch"

    # segments of different instances in the batch have different lengths 
    # => compute the max segment length Lmax and create a mask
    
    Lmax = int(len1.max().item())
    offsets = torch.arange(Lmax, device=len1.device)[None, :]      # [1, Lmax]
    mask = offsets < len1[:, None]             # [B, Lmax] True for valid positions

    # Build indices (pad where needed)
    idx1 = segment_start_idxs_1[:, None] + offsets     # [B, Lmax]
    idx2 = segment_start_idxs_2[:, None] + offsets     # [B, Lmax]
    # Gather and compute, clamping ensures that for instances where start position is high we don't go out of bounds
    batch_idx = torch.arange(B, device=len1.device)[:, None]
    
    mse_per_example = torch.zeros((B, 1), device=len1.device)
    mse_batch = 0.0
    for activations1_layer, activations2_layer in zip(activations1, activations2):    
        activation_segments1 = activations1_layer[batch_idx, idx1.clamp(max=S1-1), :]  # [B, Lmax, D]
        activation_segments2 = activations2_layer[batch_idx, idx2.clamp(max=S2-1), :]  # [B, Lmax, D]
        # activation_segments1 and activation_segments2 are aligned

        mse_full = torch.mean((activation_segments1 - activation_segments2) ** 2, dim=-1)  # [B, Lmax] 
        mse_masked = mse_full.masked_fill(~mask, 0.0)     # zero out padded positions

        # compute average dist
        # Sum valid distances and divide by valid counts
        valid_counts = mask.sum(dim=1, keepdim=True)  # [B, 1] - count of valid positions per batch
        mse_layer = mse_masked.sum(dim=1, keepdim=True) / valid_counts  # [B, 1]
        mse_per_example += mse_layer
    mse_batch = torch.mean(mse_per_example)
        
    return mse_batch, mse_per_example


def forward_pass(
    model: IntervenedModel,
    batch_inputs,
    device,
    layers,
    return_intermediate_results: bool = False,
    steering_location: Literal["question_and_answer", "answer_only"] = "answer_only",
    loss_specification: LossSpecification = LossSpecification(),
):

    if loss_specification.objective == "loglikelihood":
        return forward_pass_steered_model(
            model, batch_inputs, device, layers, return_intermediate_results
        )
    elif loss_specification.objective in ["prompt_steering_imitation", "combined"]:
        batch_inputs_prompt_steering, batch_inputs_act_steering = batch_inputs
        return forward_pass_prompt_steering_imitation(
            model,
            batch_inputs_prompt_steering,
            batch_inputs_act_steering,
            device,
            layers,
            loss_specification,
            return_intermediate_results,
            steering_location,
        )
    raise ValueError(f"Invalid objective {loss_specification.objective}")

@dataclass
class OutputsForwardPass(IntervenedModelOutputs):
    loss: torch.Tensor
    psi_loss: Optional[torch.Tensor] = None
    psi_loss_normalized: Optional[torch.Tensor] = None
    

def forward_pass_steered_model(model: IntervenedModel, batch_inputs, device, layers, return_intermediate_results: bool = False):
    """
    Performs the forward pass through the model with interventions.
    
    Args:
        model: Intervenable model with probes
        batch_inputs: Tokenized inputs
        batch_labels: Labels for the batch
        device: 
        layers: List of layer indices
        
    Returns:
        Model output with interventions
    """
    # Move inputs to device
    for k in batch_inputs:
        batch_inputs[k] = batch_inputs[k].to(device)

    # Forward pass with interventions    
    batch_inputs["output_hidden_states"] = True  # Ensure hidden states are returned
    model_outputs = model.forward(
        base_inputs=batch_inputs,
        last_system_token_positions=batch_inputs["last_system_token_positions"],
        last_input_token_positions=batch_inputs["last_input_token_positions"],
        user_steering_coeffs=batch_inputs["user_steering_coeffs"],
        return_intermediate_results=return_intermediate_results,
    )
    return OutputsForwardPass(
        loss=model_outputs.clm_outputs.loss,
        residual_stream=model_outputs.residual_stream,
        clm_outputs=model_outputs.clm_outputs,
        intervention_outputs=model_outputs.intervention_outputs,
    )


def forward_pass_prompt_steering_imitation(
    interv_model: IntervenedModel, 
    batch_inputs_prompt_steering, 
    batch_inputs_act_steering,
    device, 
    layers,
    loss_specification: LossSpecification,
    return_intermediate_results: bool = False,
    steering_location: Literal["question_and_answer", "answer_only"] = "answer_only",
    ):
    model = interv_model.model
    batch_inputs_prompt_steering = {k: v.to(device) for k, v in batch_inputs_prompt_steering.items()}
    last_system_token_positions_psteer = batch_inputs_prompt_steering.pop("last_system_token_positions")
    last_input_token_positions_psteer = batch_inputs_prompt_steering.pop("last_input_token_positions")

    with torch.no_grad():
        psteer_outputs = interv_model.forward_base(batch_inputs_prompt_steering)
        hidden_states_psteer = tuple(psteer_outputs.residual_stream[layer_idx] for layer_idx in range(interv_model.num_layers))

    outputs_steered_model = forward_pass_steered_model(
        interv_model,
        batch_inputs_act_steering,
        device,
        layers,
        return_intermediate_results=return_intermediate_results,
    )
    #hidden_states_asteer = outputs_steered_model["clm_outputs"].hidden_states
    hidden_states_asteer = tuple(outputs_steered_model.residual_stream[layer_idx] for layer_idx in range(interv_model.num_layers))
    # compute imitation loss
    loss_location = "response_only" if loss_specification.loss_on_response_only else steering_location

    positions_start_psteer = last_system_token_positions_psteer if loss_location == "question_and_answer" else last_input_token_positions_psteer
    positions_end_psteer = torch.full_like(positions_start_psteer, batch_inputs_prompt_steering["input_ids"].shape[1] - 1)

    positions_start_asteer = batch_inputs_act_steering["last_system_token_positions"] if loss_location == "question_and_answer" else batch_inputs_act_steering["last_input_token_positions"]
    positions_end_asteer = torch.full_like(positions_start_asteer, batch_inputs_act_steering["input_ids"].shape[1] - 1)
    
    if loss_specification.layers_to_imitate == "steered_only":
        hidden_states_asteer = [hidden_states_asteer[l] for l in layers] # l + 1 because hidden states include input embeddings at index 0
        hidden_states_psteer = [hidden_states_psteer[l] for l in layers]
    
    
    psi_loss, psi_loss_per_instance = mse_on_aligned_activations(
        activations1=hidden_states_asteer,
        segment_start_idxs_1=positions_start_asteer,
        segment_end_idxs_1=positions_end_asteer,
        activations2=hidden_states_psteer,
        segment_start_idxs_2=positions_start_psteer,
        segment_end_idxs_2=positions_end_psteer,
    )
    if loss_specification.normalize_psi_loss and loss_specification.average_psi_before_training:
        psi_loss_norm = psi_loss/loss_specification.average_psi_before_training
    else:
        psi_loss_norm = psi_loss  
    if loss_specification.objective == "prompt_steering_imitation":
        loss = psi_loss_norm
    elif loss_specification.objective == "combined":
        loss = outputs_steered_model.clm_outputs.loss + loss_specification.lambda_psi * psi_loss_norm
        
    return OutputsForwardPass(
        residual_stream=outputs_steered_model.residual_stream,
        clm_outputs=outputs_steered_model.clm_outputs,
        intervention_outputs=outputs_steered_model.intervention_outputs,
        loss=loss,
        psi_loss=psi_loss,
        psi_loss_normalized=psi_loss_norm,
    )


class SteeringModuleBase(torch.nn.Module):

    def __init__(self, config: SteeredModelConfig):
        super().__init__()
        if not isinstance(config, SteeredModelConfig):
            raise ValueError(f"config must be an instance of SteeredModelConfig, got {type(config)}")
        self.config = config
        
    def save(self, save_directory: str):
        try:
            os.makedirs(save_directory, exist_ok=False)
        except FileExistsError:
            raise FileExistsError(f"Directory {save_directory} already exists. Please provide a new directory to save the steering module.")
        with open(f"{save_directory}/focused_steering_module_config.json", "w") as f:
            json.dump(self.config.to_dict(), f)
        torch.save(self.state_dict(), f"{save_directory}/focused_steering_module_state_dict.pt")


def encode_texts(texts, tokenizer, add_special_tokens: bool, padding_side: Optional[str] = None):
    if tokenizer.pad_token is None:
        tokenizer = copy.deepcopy(tokenizer)
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {}
    if padding_side:
        kwargs['padding_side'] = padding_side
    if tokenizer.model_max_length and tokenizer.model_max_length < 1e6:  # to avoid 'int too big to convert'
        kwargs['max_length'] = tokenizer.model_max_length
        kwargs['truncation'] = True
    encoded = tokenizer(list(texts), 
                                return_tensors="pt", 
                                padding=True, 
                                add_special_tokens=add_special_tokens,
                                **kwargs)
    return encoded


def compute_losses(steered_model: SteeredModelBase, data: PromptSteeringImitationData, loss_specification: LossSpecification):
    losses, mean_loss, _, average_psi_loss = steered_model.predict(
        data,
        batch_size=1, 
        return_intermediate_results=False,
        loss_specification=loss_specification,
        )
    losses = np.array(losses)
    labels = np.array(data.labels if data.labels is not None else [1 if coeff > 0 else 0 for coeff in data.user_steering_coeffs])
    mean_loss_pos = losses[labels == 1].mean()
    mean_loss_neg = losses[labels == 0].mean()
    return mean_loss, mean_loss_pos, mean_loss_neg, _, average_psi_loss
