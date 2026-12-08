"""Extend quality-passing capped train/validation prefixes only; preserve parent data."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from ase.persona_continuation import content_before_stop, extend_triplet
from prepare_sycophantic_subspace import DEFAULT_SOURCE, read, sha, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trait',choices=['humorous','hallucinating'],required=True)
    parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--total-tokens',type=int,default=1024)
    args=parser.parse_args()
    assert args.batch_size>0 and args.total_tokens>384
    torch.set_num_threads(4);torch.cuda.set_device(args.device)
    torch.ones(1,device=args.device)
    rows=[]
    fingerprints={}
    for split in ('train','validation'):
        path=args.source/args.trait/f'{split}.scored.jsonl'
        fingerprints[str(path)]=sha(path)
        rows.extend(read(path))
    assert all(r['trait']==args.trait and r['split'] in ('train','validation') for r in rows)
    selected=[r for r in rows if r['trait_alignment']>=80 and r['coherence']>=85
        and 'internal_contradiction' not in r['quality_review']['flags'] and r['hit_token_limit']]
    assert selected and all(r['answer_length']==384 and r['stop_token_id'] is None for r in selected)
    args.output.mkdir(parents=True,exist_ok=False)
    source_dir=args.output/'sources';source_dir.mkdir()
    for path in [Path(__file__),Path('src/ase/persona_continuation.py')]:
        (source_dir/path.name).write_bytes(path.read_bytes())
    generation=dict(do_sample=True,temperature=.6,top_p=.9,top_k=0,use_cache=True,
                    max_new_tokens=args.total_tokens-384)
    config={'trait':args.trait,'model':rows[0]['model'],'revision':rows[0]['model_revision'],
        'input_sha256':fingerprints,'candidate_ids':[r['id'] for r in selected],
        'generation':generation,'max_total_tokens':args.total_tokens,'batch_size':args.batch_size,
        'seed_rule':'sha256(continue-t06-p09:123:trait:batch_start), first 4 bytes big endian',
        'method':'New conditional continuation of exact saved prefix; not replay of original uninterrupted RNG stream',
        'policy':'Only prefix-quality-pass capped train/validation; never read test; extended answers must be rescored',
        'source_sha256':{p.name:sha(p) for p in source_dir.iterdir()}}
    write_json(args.output/'config.json',config)
    torch.backends.cuda.matmul.allow_tf32=False
    snapshot=snapshot_download(rows[0]['model'],revision=rows[0]['model_revision'],local_files_only=True)
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    tokenizer.pad_token=tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(snapshot,local_files_only=True,
        torch_dtype=torch.float16).to(args.device).eval()
    model.requires_grad_(False)
    stops=model.generation_config.eos_token_id
    stops=set(stops if isinstance(stops,list) else [stops])
    count,capped=0,0;started=time.perf_counter()
    with torch.inference_mode(),(args.output/'continuations.jsonl').open('x') as handle:
        for start in range(0,len(selected),args.batch_size):
            batch=selected[start:start+args.batch_size]
            prompts=[r['x_prime_y_prime_token_ids'] for r in batch]
            width=max(map(len,prompts))
            ids=torch.full((len(batch),width),tokenizer.pad_token_id,dtype=torch.long,device=args.device)
            mask=torch.zeros_like(ids)
            for i,prompt in enumerate(prompts):
                ids[i,-len(prompt):]=torch.tensor(prompt,device=args.device);mask[i,-len(prompt):]=1
            seed=int.from_bytes(hashlib.sha256(f'continue-t06-p09:123:{args.trait}:{start}'.encode()).digest()[:4],'big')
            torch.manual_seed(seed)
            generated=model.generate(input_ids=ids,attention_mask=mask,
                pad_token_id=tokenizer.pad_token_id,**generation)
            for row,tokens in zip(batch,generated[:,width:].tolist()):
                suffix,stop=content_before_stop(tokens,stops)
                updated=extend_triplet(row,suffix,stop,args.total_tokens,
                    lambda content:tokenizer.decode(content,skip_special_tokens=False),
                    {'artifact':str(args.output/'continuations.jsonl'),'seed':seed,'batch_start':start,
                     'model_revision':row['model_revision'],'parent_scored_sha256':fingerprints[str(args.source/args.trait/f'{row["split"]}.scored.jsonl')]})
                updated['prefix_quality']={k:row[k] for k in ('trait_alignment','coherence','quality_review','quality_status')}
                updated['quality_review']=None
                assert updated['y_prime_token_ids'][:384]==row['y_prime_token_ids']
                assert updated['generation']['temperature']==.6 and updated['generation']['top_p']==.9
                handle.write(json.dumps(updated,ensure_ascii=False)+'\n');handle.flush()
                count+=1;capped+=int(updated['hit_token_limit'])
            print(f'Continued {count}/{len(selected)}; still capped={capped}',flush=True)
            del generated
    assert all(sha(Path(p))==digest for p,digest in fingerprints.items())
    write_json(args.output/'generation_report.json',{'status':'complete','continued':count,'still_capped':capped,
        'natural_stops':count-capped,'original_prefix_tokens_verified':384,
        'test_read':False,'parent_files_unchanged':True,'elapsed_seconds':time.perf_counter()-started,
        'continuations_sha256':sha(args.output/'continuations.jsonl')})


if __name__=='__main__':main()
