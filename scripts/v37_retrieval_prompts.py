#!/usr/bin/env python3
"""Compare starting prompt token IDs under the v3.6 and requalified v3.7 training banks."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from frontier_feedback_audit import replay_tokenizer, sealed_schedule
from frontier_model import BANK_REPORT, CONTEXT, HORIZON, load_index
from replicate import RECEIPT, ROOT, digest, read
from rl.equality_explorer.hybrid_neural import make_prompt, prompt_digest
from v37_cpu import STUDY, load_handoff
from v37_model import validated_index


def compare(base, study):
    tokenizer, _ = replay_tokenizer(base)
    schedule = sealed_schedule()
    residual = {r['input_key'] for r in load_handoff(study).residual}
    original = load_index(schedule)
    current, bank = validated_index(study)
    changed, raw_changes = [], Counter()
    all_prompts = sha256()
    for row in schedule:
        prompts = []
        rendered = []
        retrieved = []
        for index in (original, current):
            examples = index.search(row)
            retrieved.append([e['example_id'] for e in examples])
            retrieval = dict(id=row['id'], input_key=row['input_key'], examples=examples)
            ids, shown = make_prompt(tokenizer, row, retrieval, CONTEXT, HORIZON)
            prompts.append(prompt_digest(ids))
            rendered.append(shown)
        key = row['input_key']
        in_residual = key in residual
        all_prompts.update(f"{key} {prompts[0]} {prompts[1]}\n".encode())
        if retrieved[0] != retrieved[1]:
            raw_changes['all'] += 1
            raw_changes['residual'] += in_residual
        if prompts[0] != prompts[1]:
            changed.append(dict(input_key=key, origin=row['origin'], residual=in_residual,
                                v36_prompt_sha256=prompts[0], v37_prompt_sha256=prompts[1],
                                v36_shown_example_ids=rendered[0], v37_shown_example_ids=rendered[1]))
    return dict(
        registered_design_sha256=digest(study / 'design.json'), handoff_sha256=digest(study / 'handoff.json'),
        base_receipt_sha256=digest(RECEIPT), base_revision=read(RECEIPT)['revision'], context=CONTEXT, horizon=HORIZON,
        producer_sha256=digest(Path(__file__)), prompt_builder_sha256=digest(ROOT / 'rl/equality_explorer/hybrid_neural.py'),
        v36_training_bank_sha256=read(BANK_REPORT)['build_report']['index_sha256'],
        v37_training_bank_sha256=bank['build_report']['index_sha256'],
        all_ordered_input_and_prompt_triples_sha256=all_prompts.hexdigest(),
        population=len(schedule), residual=len(residual), changes_in_retrieved_examples=raw_changes,
        changed_initial_prompts=dict(all=dict(Counter(r['origin'] for r in changed)),
                                     residual=dict(Counter(r['origin'] for r in changed if r['residual']))),
        changed=changed,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--study', type=Path, default=STUDY)
    parser.add_argument('--output', type=Path, help='Default STUDY/retrieval/initial-prompt-comparison.json')
    args = parser.parse_args()
    output = args.output or (args.study / 'retrieval/initial-prompt-comparison.json')
    result = compare(args.base, args.study)
    if output.exists():
        if read(output) != result:
            raise ValueError(f'Existing prompt comparison differs: {output}')
    else:
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result['changed_initial_prompts']))
