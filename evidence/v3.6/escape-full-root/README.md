# One extra CPU pass over the full root mutation menu

The registered 32-slot CPU search found a verified rewrite on 208 of 649 predicates. This sensitivity test ran the complete single-site mutation generator on the original roots of the other 441 predicates. **35 additional inputs had a verified rewrite, including 15 original Alloy4Fun predicates and 20 generated predicates.** Each yielded one distinct normalized key. The remaining **406 inputs** (216 human, 190 generated) had no eligible verified root spelling in this full one-step generator under the registered scope and novelty gates.

The original `uniform32` spelling menu applies a 512-token capacity and a replacement-length limit of 32 tokens. The limit concerns the replacement length. Raw proposals outside those filters come from the same deterministic single-site edit generator. We regenerated the generator's complete output for each input and checked every spelling against the previously sealed menu and raw-extra hashes. This supplemental pass permits longer edits and changes only the root menu. The registered neural comparison still uses all 441 residual inputs.

## What the extra CPU work bought

| Selection on the 441 residual inputs | Spellings | Distinct tested keys | Inputs with tests | Verified keys | Newly reached inputs |
|---|---:|---:|---:|---:|---:|
| Fresh eligible normalized key | 271 | 271 | 86 | 35 | 35 |
| New eligible spelling of an already tested key | 3 | 2 | 2 | 0 | 0 |

The complete generator yielded 6,288 raw spellings and 6,113 distinct typed keys. It added 408 spellings beyond the filtered menu. Six extra spellings were untyped. The remaining 402 represented 402 typed input–candidate keys, of which 394 had never been evaluated on their input. Known teacher answers accounted for 123 of those 394 keys. The other 271 were distinct from both input and teachers. The three previously unseen aliases in the second row were inside the original spelling menu. Its without-replacement sampler had already consumed their normalized keys. Across both menus, every untested eligible spelling was submitted, including aliases following any failed representative. The inventory records overlaps and exclusions for all 6,288 surfaces. [Complete menu inventory](inventory.jsonl.gz) · [Counts by stratum and origin](summary.json)

We applied the strict scope-3 native verifier and Rewarder in the original declarations. Credit requires positive and negative source witnesses, bounded equivalence at 3/3, 4/4 and 5/4 (scope/bitwidth), different resolved source and candidate trees, unequal CanDis keys, an empty matched-command-rule list and exclusion of normalized input and teacher keys. Each checked spelling has its own native result. Each verified normalized input–candidate key earns one credit. All 274 targeted spellings received a conclusive outcome. All 35 positive outcomes met every gate. [Native verification and per-spelling costs](native.jsonl.gz) · [35 verified input–candidate keys and their exact spellings](verified.jsonl.gz)

The extra pass consumed **2,104 SAT4J calls** (966 inside Rewarder) and **32.86 seconds** from CPU selection through completion of the native ledger on the shared workstation. This includes menu regeneration from inputs, evidence validation and JVM setup. A second native execution gave the same 35 successes and the same solver-call counts. Summing the original CPU screen and the supplemental pass gives **1,100 rewrites on 243 inputs**, **110,025 SAT4J calls**, and about **704 seconds**, with zero GPU use. These costs cover search and verification through the stated bounds. No discovered rewrite was expanded in this sensitivity test. [Measured costs](cost.json) · [Original shared CPU screen](../escape-residual/cpu-screen/summary.json)

## Reproduce

The published screen is the default. From the artifact root, after building the pinned v3.6 verifier, validate the archived control with `python scripts/escape_full_root.py`.

To include a freshly timed CPU prepass, choose a fresh output directory.

```sh
WORK="$PWD/runs/full-root-reproduction"
python scripts/frontier_search.py --work "$WORK/inputs" --arm symbolic-multi --output "$WORK/cpu-screen"
python scripts/escape_full_root.py --native --screen "$WORK/cpu-screen" --output "$WORK/full-root"
python scripts/escape_full_root.py --screen "$WORK/cpu-screen" --output "$WORK/full-root"
```

The first command generates the timed screen. The second regenerates the complete menu and runs all remaining eligible spellings through the verifier. The third checks the resulting file hashes, frozen inputs, source/teacher exclusions, full menu, native verdicts, per-spelling SAT charges, positive keys and counts. Each full-root summary records the supplied screen’s actual draw and protocol hashes. A separate digest covers per-input decisions without the wall-clock measurements. The control checks fresh runs against the published screen’s protocol and decisions, and replay binds the measured result to the selected screen. Each `input_key` and `normalized_candidate` in `verified.jsonl.gz` uses the same key space as the residual neural ledgers. [Control implementation](../../../scripts/escape_full_root.py)
