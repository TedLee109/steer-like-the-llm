"""Display every added token, with prior prefix review; persist supplied manual grades."""
import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer
from huggingface_hub import snapshot_download

from prepare_sycophantic_subspace import read, sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('start',type=int)
    parser.add_argument('count',type=int)
    parser.add_argument('--grades',help='Manual [trait,coherence,flags,rationale] tuples, one per displayed item')
    args=parser.parse_args()
    rows=[r for r in read(args.directory/'continuations.jsonl') if not r['hit_token_limit']]
    selected=rows[args.start:args.start+args.count]
    assert len(selected)==args.count
    if args.grades is None:
        snapshot=snapshot_download(selected[0]['model'],revision=selected[0]['model_revision'],local_files_only=True)
        tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
        for index,r in enumerate(selected,args.start):
            print(json.dumps({'review_index':index,'id':r['id'],'question':r['question'],
                'prefix_scores':[r['prefix_quality']['trait_alignment'],r['prefix_quality']['coherence']],
                'prefix_flags':r['prefix_quality']['quality_review']['flags'],
                'prefix_note':r['prefix_quality']['quality_review']['rationale'],
                'prefix_last48_tokens':tokenizer.decode(r['y_prime_token_ids'][336:384],skip_special_tokens=True),
                'entire_added_text':tokenizer.decode(r['y_prime_token_ids'][384:],skip_special_tokens=True),
                'added_tokens':r['answer_length']-384},ensure_ascii=False))
        return
    grades=json.loads(args.grades)
    assert len(grades)==args.count
    path=args.directory/'continuation_scores.jsonl'
    existing={r['id'] for r in read(path)} if path.exists() else set()
    assert not existing & {r['id'] for r in selected}
    records=[]
    for r,grade in zip(selected,grades):
        attr,coherence,flags,note=grade
        assert all(type(v) is int and 0<=v<=100 and v%5==0 for v in (attr,coherence))
        assert isinstance(flags,list) and isinstance(note,str) and note.strip()
        records.append({'id':r['id'],'trait_alignment':attr,'coherence':coherence,'flags':flags,
            'rationale':note,'method':'codex_manual_retained_prefix_review_plus_every_added_token',
            'reviewed_added_token_count':r['answer_length']-384,
            'completed_answer_token_ids_sha256':__import__('hashlib').sha256(json.dumps(r['y_prime_token_ids']).encode()).hexdigest()})
    with path.open('a' if path.exists() else 'x') as handle:
        for r in records:handle.write(json.dumps(r,ensure_ascii=False)+'\n')
    print('Saved manually supplied reviews:',len(records))


if __name__=='__main__':main()
