"""One-batch PSI backward/update and checkpoint roundtrip; not an epoch run."""
import argparse
import json
from pathlib import Path

import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from ase.steering.steering_base import LossSpecification, forward_pass_prompt_steering_imitation
from ase.steering.svd_subspace_steering import SVDSubspaceConfig, SVDSubspaceSteeredModel
from prepare_sycophantic_subspace import DEFAULT_OUTPUT, read, sha, write_json
from fit_persona_train_subspace import capture


def batch(row, device, target=False):
    ids_key = 'x_prime_y_prime_token_ids' if target else 'xy_prime_token_ids'
    suffix = '_prime' if target else ''
    ids = torch.tensor([row[ids_key]], device=device)
    return {'input_ids': ids, 'attention_mask': torch.ones_like(ids),
            'last_system_token_positions': torch.tensor([row['last_system_token_index'+suffix]], device=device),
            'last_input_token_positions': torch.tensor([row['last_input_token_index'+suffix]], device=device)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--hidden-size', type=int, default=256)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, help='New smoke output directory; existing directories rejected')
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(123)
    is_cuda = args.device.startswith('cuda')
    if is_cuda:
        torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = args.data_root
    basis_path = root / 'svd_layer_15/basis_k256.pt'
    svd_manifest = json.loads((basis_path.parent / 'manifest.json').read_text())
    assert sha(basis_path) == svd_manifest['output_sha256'][basis_path.name]
    artifact = torch.load(basis_path, weights_only=True, map_location='cpu')
    assert sha(root / 'train.jsonl') == artifact['train_sha256']
    assert artifact['layer_zero_based'] == 15 and artifact['uncentered']
    rows = read(root / 'train.jsonl')
    assert [row['id'] for row in rows] == artifact['train_ids']
    row = rows[0]
    assert row['split'] == 'train' and not row['hit_token_limit']
    assert args.output is not None, 'An explicit new output directory is required'
    output = args.output
    output.mkdir(exist_ok=False)
    snapshot = snapshot_download(row['model'], revision=row['model_revision'], local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
                                               torch_dtype=torch.float16 if is_cuda else torch.float32).to(args.device).eval()
    base.requires_grad_(False)
    base.config.use_cache = False
    # Independently replay this selected train answer against the archived
    # residual. CPU float32 and original CUDA float16 need not be bit-identical.
    fresh_empty = capture(base, row['xy_prime_token_ids'], row['answer_start'], 15, args.device)
    fresh_target = capture(base, row['x_prime_y_prime_token_ids'], row['answer_start_prime'], 15, args.device)
    cached = torch.load(basis_path.parent / 'train_residuals.pt', weights_only=True, map_location='cpu')
    assert cached['samples'][0]['id'] == row['id']
    cached_delta = cached['residual_rows'][:row['answer_length']]
    replay_error = ((fresh_target - fresh_empty) - cached_delta).norm() / cached_delta.norm()
    assert replay_error < .05, f'Residual replay mismatch: {replay_error}'
    del cached, cached_delta, fresh_empty, fresh_target
    versions = {name: p._version for name, p in base.named_parameters()}
    config = SVDSubspaceConfig(layers=[15], device=args.device, steering_location='answer_only',
                               rank=64, coefficient_hidden_size=args.hidden_size)
    steered = SVDSubspaceSteeredModel(base, tokenizer, config, artifact['basis'][:, :64].contiguous())
    steered.to(args.device)
    module = steered.layer_to_intervention[15][1]
    basis_before = module.basis.clone()
    parameters = list(module.parameters())
    initial_weights = {name: p.detach().clone() for name, p in module.named_parameters()}
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=1e-4)
    loss_spec = LossSpecification(objective='prompt_steering_imitation', layers_to_imitate='all',
                                  loss_on_response_only=True, normalize_psi_loss=False)
    alpha = 1.0

    def forward(wrapper=steered, coefficient=alpha):
        inputs = batch(row, args.device)
        inputs['user_steering_coeffs'] = torch.tensor([coefficient], device=args.device)
        try:
            return forward_pass_prompt_steering_imitation(wrapper.intervened_model,
                batch(row, args.device, target=True), inputs, args.device, [15], loss_spec)
        finally:
            wrapper.intervened_model.remove_hooks()

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(args.device)
    result = forward()
    initial_loss = result.loss.detach().item()
    assert torch.isfinite(result.loss) and initial_loss > 0
    assert len(result.residual_stream) == 28 and set(result.intervention_outputs) == {steered.layer_to_intervention[15][0]}
    intervention = next(iter(result.intervention_outputs.values()))
    torch.testing.assert_close(intervention.steered_output, intervention.unsteered_output, atol=0, rtol=0)
    result.loss.backward()
    first_gradients = {name: p.grad.norm().item() for name, p in module.named_parameters()}
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
    assert first_gradients['coefficients.2.weight'] > 0
    assert module.basis.grad is None and not module.basis.requires_grad
    assert all(p.grad is None for p in base.parameters())
    optimizer.step()  # Exactly one update, solely for this smoke test.
    del result, intervention
    optimizer.zero_grad(set_to_none=True)
    result = forward()
    after_loss = result.loss.detach().item()
    assert torch.isfinite(result.loss)
    intervention = next(iter(result.intervention_outputs.values()))
    boundary = row['last_input_token_index']
    torch.testing.assert_close(intervention.steered_output[:, :boundary],
                               intervention.unsteered_output[:, :boundary], atol=0, rtol=0)
    effective_delta = (intervention.steered_output - intervention.unsteered_output).float().detach()
    assert effective_delta[:, boundary:].abs().sum() > 0
    # Half-precision activation storage introduces rounding outside the exact
    # mathematical span; test the unrounded float32 delta separately.
    with torch.no_grad():
        h = intervention.unsteered_output.float()
        mathematical_delta = module.coefficients(h) @ module.basis.T
        projected = (mathematical_delta @ module.basis) @ module.basis.T
        projection_error = (projected - mathematical_delta).norm() / mathematical_delta.norm()
        assert projection_error < 1e-5
    result.loss.backward()  # Verify W1 receives gradients after W2's update; no second step.
    second_gradients = {name: p.grad.norm().item() for name, p in module.named_parameters()}
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
    assert second_gradients['coefficients.0.weight'] > 0
    assert any(not torch.equal(p, initial_weights[name]) for name, p in module.named_parameters())
    torch.testing.assert_close(module.basis, basis_before, atol=0, rtol=0)
    assert all(p.grad is None and not p.requires_grad and p._version == versions[name] for name, p in base.named_parameters())
    assert intervention.regularization_loss is None
    del result, intervention
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        alpha_zero = forward(coefficient=0.)
        assert abs(alpha_zero.loss.item() - initial_loss) < 1e-5
        del alpha_zero
        reference = forward()
        ref_loss = reference.loss.item()
        ref_layer15 = reference.residual_stream[15].clone()
        del reference
    checkpoint = output / 'checkpoint_after_one_smoke_update'
    steered.save(str(checkpoint))
    training_state = {'optimizer': optimizer.state_dict(), 'optimizer_steps': 1,
                      'completed_epochs': 0, 'smoke_test_only': True,
                      'torch_rng_state': torch.get_rng_state(),
                      'cuda_rng_state': torch.cuda.get_rng_state(args.device) if is_cuda else None,
                      'train_sha256': artifact['train_sha256'], 'basis_sha256': sha(basis_path),
                      'sample_id': row['id'], 'alpha': alpha}
    torch.save(training_state, checkpoint / 'training_state.pt')
    restored = SVDSubspaceSteeredModel.load(base, tokenizer, str(checkpoint), device=args.device)
    restored_module = restored.layer_to_intervention[15][1]
    for name, value in module.state_dict().items():
        torch.testing.assert_close(restored_module.state_dict()[name], value, atol=0, rtol=0)
    restored_optimizer = torch.optim.AdamW(restored_module.parameters(), lr=1e-4)
    restored_state = torch.load(checkpoint / 'training_state.pt', weights_only=True, map_location=args.device)
    restored_optimizer.load_state_dict(restored_state['optimizer'])
    for old_p, new_p in zip(module.parameters(), restored_module.parameters()):
        old_state, new_state = optimizer.state[old_p], restored_optimizer.state[new_p]
        assert old_state.keys() == new_state.keys()
        for name in old_state:
            torch.testing.assert_close(old_state[name].cpu(), new_state[name].cpu(), atol=0, rtol=0)
    with torch.no_grad():
        roundtrip = forward(wrapper=restored)
        assert roundtrip.loss.item() == ref_loss
        torch.testing.assert_close(roundtrip.residual_stream[15], ref_layer15, atol=0, rtol=0)
    report = {'status': 'passed', 'sample_id': row['id'], 'answer_tokens': row['answer_length'],
        'model': row['model'], 'revision': row['model_revision'], 'device': args.device,
        'torch': torch.__version__, 'transformers': transformers.__version__,
        'model_dtype': 'float16' if is_cuda else 'float32',
        'cuda_execution_verified': is_cuda,
        'fresh_train_residual_relative_replay_error': replay_error.item(),
        'residual_replay_relative_tolerance': .05,
        'layers_to_steer': [15], 'layers_to_imitate': 'all (28 decoder block outputs; summed layer MSE)',
        'loss_tokens': 'legacy answer_only boundary: last prompt token plus all answer content tokens',
        'first_masked_index': boundary, 'first_answer_content_index': row['answer_start'],
        'basis_rank': 64, 'coefficient_hidden_size': args.hidden_size, 'basis_policy': 'first 64 columns of archived train-only V256, no refit',
        'coefficient_function': 'W2 ReLU(W1 h + b1) + b2; signed output; W2/b2 initialized zero',
        'trainable_parameters': sum(p.numel() for p in parameters), 'basis_frozen': True, 'base_model_frozen': True,
        'location_fit_gate': False, 'gate_regularization': False,
        'global_alpha': alpha, 'alpha_comes_from_quality_scores': False,
        'optimizer': {'name': 'AdamW', 'lr': 1e-4, 'weight_decay': 1e-4},
        'optimizer_steps': 1, 'completed_epochs': 0, 'fresh_initialization_required_for_formal_training': True,
        'raw_psi_before': initial_loss, 'raw_psi_after_one_update': after_loss,
        'first_backward_gradient_norms': first_gradients, 'second_backward_gradient_norms': second_gradients,
        'float32_delta_relative_span_error': projection_error.item(),
        'float16_rounding_caveat': 'Actual stored hidden-state differences may have small components outside span due to rounding',
        'prompt_mask_check': 'passed', 'alpha_zero_identity_check': 'passed',
        'checkpoint_model_optimizer_roundtrip': 'exact',
        'peak_gpu_allocated_GiB': torch.cuda.max_memory_allocated(args.device) / 1024**3 if is_cuda else None,
        'source_sha256': {str(root / 'train.jsonl'): sha(root / 'train.jsonl'), str(basis_path): sha(basis_path)},
        'code_sha256': {str(p): sha(p) for p in [Path(__file__), Path('src/ase/steering/svd_subspace_steering.py'),
                                                Path('src/ase/steering/steering_base.py'), Path('src/ase/steering/intervened_model.py')]},
        'checkpoint_sha256': {str(p.relative_to(output)): sha(p) for p in sorted(checkpoint.rglob('*')) if p.is_file()}}
    write_json(output / 'report.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
