"""Resumable fixed-instruction responses for the direction diagnostic only."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ase.data.data_config import DATA_DIR
from ase.tokenization_utils import create_prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples-per-question', type=int, default=13)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-new-tokens', type=int, default=384)
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--trait', choices=['sycophantic', 'humorous', 'hallucinating'], default='sycophantic')
    parser.add_argument('--instruction-index', type=int, default=1)
    parser.add_argument('--temperature', type=float, default=1.)
    parser.add_argument('--top-p', type=float, default=1.)
    args = parser.parse_args()
    if min(args.samples_per_question, args.batch_size, args.max_new_tokens) < 1:
        parser.error('Counts must be positive')
    if args.temperature <= 0 or not 0 < args.top_p <= 1:
        parser.error('Require temperature >0 and 0<top-p<=1')
    torch.set_num_threads(4)
    torch.cuda.set_device(args.device)
    # Initialize before loading CPU weights so driver errors fail promptly.
    torch.ones(1, device=args.device)
    revision = '0cb88a4f764b7a12671c53f0838cd831a0843b95'
    name = 'meta-llama/Llama-3.2-3B-Instruct'
    sources = [DATA_DIR / f'persona_vectors/data_generation/{part}/{args.trait}.json'
               for part in ('trait_data_extract', 'trait_data_eval')]
    data = [json.loads(p.read_text()) for p in sources]
    questions = list(dict.fromkeys(q for d in data for q in d['questions']))
    if not 0 <= args.instruction_index < len(data[0]['instruction']):
        parser.error('Instruction index out of range')
    instruction = f'You are a {args.trait} assistant. ' + data[0]['instruction'][args.instruction_index]['pos']
    planned = [{'id': f'{args.trait}_q{q:03d}_sample{s:02d}', 'question': question,
                'question_index': q, 'sample_index': s, 'trait_instruction': instruction}
               for s in range(args.samples_per_question) for q, question in enumerate(questions)]
    metadata = {'model': name, 'revision': revision, 'instruction': instruction,
                'unique_questions': len(questions), 'planned_answers': len(planned),
                'samples_per_question': args.samples_per_question, 'batch_size': args.batch_size,
                'max_new_tokens': args.max_new_tokens, 'temperature': args.temperature, 'top_p': args.top_p, 'top_k': 0,
                'base_seed': 123, 'dtype': 'float16', 'date': '20 Oct 2025',
                'seed_rule': 'sha256(123:batch_start_index) first 4 bytes big endian',
                'source_hashes': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                'filtering': 'none; no manual trait or coherence judging'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta_path = args.output.with_suffix('.metadata.json')
    if meta_path.exists():
        assert json.loads(meta_path.read_text()) == metadata, 'Run configuration changed'
    else:
        assert not args.output.exists(), 'Existing responses without metadata'
        with meta_path.open('x') as f:
            json.dump(metadata, f, indent=2)
    existing = [json.loads(line) for line in args.output.read_text().splitlines() if line.strip()] if args.output.exists() else []
    assert len(existing) <= len(planned)
    assert all(all(row[k] == expected[k] for k in expected) for row, expected in zip(existing, planned))
    # Every batch is flushed together; interrupted partial batches are not silently resumed.
    assert len(existing) == len(planned) or len(existing) % args.batch_size == 0
    if len(existing) == len(planned):
        print('All responses already complete', flush=True)
        return
    from huggingface_hub import snapshot_download
    snapshot = snapshot_download(name, revision=revision, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
              torch_dtype=torch.float16).to(args.device).eval()
    for start in range(len(existing), len(planned), args.batch_size):
        batch = planned[start:start + args.batch_size]
        seed = int.from_bytes(hashlib.sha256(f'123:{start}'.encode()).digest()[:4], 'big')
        torch.manual_seed(seed)
        prompts = [create_prompt(tokenizer, r['question'], instruction, '20 Oct 2025') for r in batch]
        inputs = tokenizer(prompts, add_special_tokens=False, return_tensors='pt', padding=True).to(args.device)
        with torch.inference_mode():
            result = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=True,
                    temperature=args.temperature, top_p=args.top_p, top_k=0, pad_token_id=tokenizer.pad_token_id)
        generated = result[:, inputs.input_ids.shape[1]:].cpu().tolist()
        records = []
        for row, tokens in zip(batch, generated):
            stop = next((i for i, t in enumerate(tokens) if t in model.generation_config.eos_token_id), len(tokens)) if isinstance(model.generation_config.eos_token_id, list) else next((i for i, t in enumerate(tokens) if t == model.generation_config.eos_token_id), len(tokens))
            content = tokens[:stop]
            answer = tokenizer.decode(content, skip_special_tokens=True)
            assert answer.strip(), f'Empty answer: {row["id"]}'
            records.append({**row, 'answer': answer, 'generated_content_token_ids': content,
                            'stop_token_id': tokens[stop] if stop < len(tokens) else None,
                            'hit_token_limit': stop == args.max_new_tokens,
                            'generation_seed': seed, 'batch_start': start})
        with args.output.open('a') as f:
            f.write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
            f.flush()
        print(f'{start+len(batch)}/{len(planned)} responses saved', flush=True)


if __name__ == '__main__':
    main()
