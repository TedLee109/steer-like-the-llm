# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

from ase.data.data_config import IF_EVAL_REPO
import sys
sys.path.append(str(IF_EVAL_REPO.parent))

from instruction_following_eval.evaluation_lib import test_instruction_following_loose

def score_format_comparison(root):
    """Score the matched fixed-alpha test with upstream checkers, preserving key-level outcomes."""
    import csv
    import hashlib
    import json
    from langdetect import DetectorFactory
    from instruction_following_eval.evaluation_lib import InputExample, test_instruction_following_strict

    DetectorFactory.seed = 123
    def read(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    details, summary, paired = [], [], []
    for instruction in ('english_lowercase','quotation','json_format'):
        runs = root/instruction
        reference = json.loads((runs/'original/config.json').read_text())
        keys = reference['test_keys']
        assert len(set(keys)) == len(keys)
        per_method = {}
        for run in ('original','local_mask','apsr','baselines'):
            cfg = json.loads((runs/run/'config.json').read_text())
            assert all(cfg[k]==reference[k] for k in ('train_ids','validation_ids','test_keys','train_sha256','test_source_sha256','snapshot'))
            rows = read(runs/run/'responses.jsonl')
            for method in (('no_instruction','text_instruction') if run=='baselines' else (run,)):
                group = [r for r in rows if r['method']==method]
                assert [r['key'] for r in group]==keys
                outcomes = {}
                for r in group:
                    answer = r['response']
                    item = InputExample(r['key'],[r['instruction']],r['prompt'],r['kwargs'])
                    lookup = {r['prompt']:answer}
                    strict = test_instruction_following_strict(item,lookup).follow_all_instructions
                    loose = test_instruction_following_loose(item,lookup).follow_all_instructions
                    outcomes[r['key']] = (strict,loose)
                    details.append(dict(instruction=instruction,method=method,key=r['key'],strict=strict,loose=loose,
                                        response_sha256=hashlib.sha256(answer.encode()).hexdigest()))
                per_method[method] = outcomes
                summary.append(dict(instruction=instruction,method=method,n=len(group),
                                    strict=sum(v[0] for v in outcomes.values()),loose=sum(v[1] for v in outcomes.values())))
        for metric,index in [('strict',0),('loose',1)]:
            old = {k for k,v in per_method['original'].items() if v[index]}
            new = {k for k,v in per_method['local_mask'].items() if v[index]}
            paired.append(dict(instruction=instruction,metric=metric,original_only=sorted(old-new),local_mask_only=sorted(new-old)))
    for name, rows in [('scores',details),('summary',summary),('paired',paired)]:
        with (root/f'{name}.csv').open('x',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    score_format_comparison(parser.parse_args().root)
