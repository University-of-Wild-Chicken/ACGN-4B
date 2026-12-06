# Full-menu CPU screening before neural search

Each of the three frozen Qwen3.5-4B continuations gets 5,192 held-out draws. All draws go to predicates on which the two CPU stages found zero verified rewrites. [Results](results.md) · [CPU screen](cpu-screen/summary.json) · [Full root menu](full-root/summary.json) · [Independent adjudication](audit/summary.json)

## Search and allocation

1. Give each of 649 predicates 32 slots of without-replacement, multi-hop symbolic search. For each of the 441 zero-hit inputs, enumerate the complete one-edit generator at the original root, including candidates outside the usual token-length limits. Evaluate all remaining eligible spellings, including aliases of previously evaluated keys. Input and teacher keys are ineligible.
2. Fix the residual cohort **before** the larger-scope checks. All three arms inherit the same CPU evidence, including unsuccessful checks. For the 406 remaining inputs, this adds 181 actual full-menu checks across 53 inputs to the first CPU stage's histories. These warm records consume zero neural slots. Input and teacher exclusions remain separate from the cache of evaluated spellings.
3. Give each residual predicate twelve neural draws. Award a thirteenth to the first 320 inputs under the registered seeded hash of their input keys. Each arm spends 5,192 neural draws and allocates 15,576 mutation slots. For the first ten draws, two neural proposals precede six mutation slots. Each later neural draw precedes three mutation slots. An empty mutation pool consumes its allotted slot with zero verifier calls.
4. Keep BM25, sampling settings and the allocation fixed. Later prompts can show verified pivots from the same run. Compare the original RLOO+KL weights with discovery-only blocking, the same weights with all-sampled token-body blocking, and the escape-trained RLOO+KL weights with all-sampled blocking. Both adapters have 706 training updates. All-sampled blocking includes malformed completions. The escape-trained adapter earned its correctness point only when CanDis explicitly missed a verified equivalence.
5. Count each (original input, normalized candidate) once per arm. All discoveries pass Alloy scopes 3, 4 and 5 against the original predicate, Rewarder and CanDis exclusion. Independently replay credited and borderline continuation surfaces. If either resolved endpoint of a credited pair contains a cardinality operator, check the pair at scope/bitwidth 8/3, 8/4 and 16/4 under the original declarations. Remove a normalized pair in every arm if any credited spelling has a concrete counterexample. Report inconclusive checks separately. Each descendant is judged against the original input even if its parent is later refuted.

Wall and CUDA-stream seconds in each arm describe the online run. The common CPU search is charged once per complete pipeline. Independent replay and post-search cardinality checks are outside the search clock. The earlier [441-input experiment](../escape-residual/README.md) allocated only 4,776 of its probes to these 406 predicates. The two experiments have different budgets on the residual, CPU caches and inference batches.

## Reproduce

The [fresh run recipe](../../../docs/full-menu-406-run.md) rebuilds both CPU stages, evaluates the three archived adapters serially and verifies their discoveries.

To recount the archived experiment offline, run the following from the repository root. The independent audit validates the recorded scope and bitwidth for every checked surface, the normalized history inherited by each input, and the neural draw and mutation cadence of every arm.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
python scripts/fullmenu406_verify.py
python scripts/full_menu_cpu_audit.py
python scripts/fullmenu406_intervals.py | cmp - evidence/v3.6/full-menu-406/paired-intervals.json
```
