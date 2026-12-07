# ACGN-4B

ACGN-4B tests whether a local Qwen3.5-4B model can propose equivalent Alloy predicates that give uniform mutation search better starting points. It includes the masked Alloy4Fun corpus, train/test schedules, both 706-update training trajectories, QLoRA and RLVR training code, BM25 retrieval, and proposal-level evidence for the reported comparisons.

The exporter masks declarations and binders using 128 signature names, 128 field names, and 256 bound-variable names. The 4B model reads these names with its native tokenizer.

Fresh experiments use the annotated ACGN **v3.6** release at commit `444c4079f8b67f2d4940ed660662fef755d70487`. The original experiments used `9551f35d0f011ef1ac2c6382eaf32574d1322ff8`. [Dependency lock](deps/acgn.json) · [Historical results](docs/results.md) · [v3.6 checks](evidence/v3.6)

## Verify a fresh clone

These commands verify the archived frontier evidence and recount the four-arm comparison on CPU. They require Git, Python 3.9 or newer, and GNU `sha256sum`.

```bash
git clone https://github.com/University-of-Wild-Chicken/ACGN-4B.git
cd ACGN-4B
(cd evidence/v3.6/frontier && sha256sum -c SHA256SUMS)
python3 evidence/v3.6/matched-706/recount.py
```

The artifact includes the three measured inference adapters. For fresh generation or training, download the pinned Qwen base separately. [Setup and model download](docs/replication.md)

## Frontier search and group-credit RLVR

The [CanDis escape study](docs/escape-search.md) groups historical hybrid discoveries into rule families, checks declaration dependence and integer overflow, and uses the local model only on predicates where the registered zero-GPU multi-hop search found no rewrite. [Rule-family catalog](evidence/v3.6/escape-families/results.md) · [CPU-first search protocol](evidence/v3.6/escape-residual/README.md) · [Lean proofs of representative laws](proofs/EscapeLaws.lean)

A fresh full-menu CPU pass found 1,100 rewrites on 243 inputs. Spending every one of 5,192 neural draws on the remaining 406 predicates gave 288, 302 and 378 distinct rewrites after larger-scope cardinality checks for discovery-only RLOO, all-sampled RLOO and all-sampled escape-trained RLOO, respectively. The three arms reached 32, 34 and 38 of the 216 remaining human inputs. The earlier 441-input search spent 4,776 draws on this subgroup. [Full-budget comparison](evidence/v3.6/full-menu-406/results.md) · [Reproduction commands](docs/full-menu-406-run.md) · [Earlier allocation](evidence/v3.6/escape-study/results.md)

Three fresh paired search seeds gave a smaller average difference. After larger-scope checks, escape-trained RLOO averaged **297.7 surviving rewrites** and **32.7 human inputs reached** per run, versus **292.0** and **35.0** for standard RLOO with the same all-sampled mask. Both outcomes improved on one of the three seeds. [Seed-by-seed comparison and budgets](evidence/v3.6/full-menu-multiseed/results.md)

The current symbolic baseline draws without replacement from the union of the verified parents’ mutation menus. The rolling hybrid uses the same pool and can show a previously verified predicate to its next Qwen draw. Fresh training uses eight-way leave-one-out credit and a KL penalty to the frozen base. [Search, cost curves and native evidence](evidence/v3.6/frontier/README.md) · [Live BM25 policy](docs/hybrid.md) · [Training and evaluation commands](docs/symmetric-rlvr.md) · [Exact inference adapters](replication/adapters/README.md) · [Why human predicates yield fewer pivots](docs/human-pivots.md)

At 32 slots per input, root-only symbolic mutation found 282 verified rewrites and multi-hop mutation found 1,065. The original-adapter hybrids found 1,086 with the original prompt and 1,110 with a frontier-conditioned prompt. The RLOO+KL frontier hybrid found 1,085. The two original-adapter hybrids both reached 250 of 649 inputs. [Five-arm table and resource comparisons](evidence/v3.6/frontier/results.md) · [Anonymous ACM paper](paper/paper.pdf)

## Earlier frozen v3.6 results

With eight attempts on each of 649 held-out predicates, uniform mutation found 140 distinct verified nonteacher rewrites outside CanDis, direct RLVR found 62, untuned Qwen found 47, and SFT+RLVR found 11. The two RLVR paths completed 706 updates on the same inputs with the same rewards. Typed repeat rates were 36.73%, 35.71%, 31.74%, and 74.80%, respectively. The following CPU command recounts the fresh run from its archived draws. [Evidence and replay instructions](evidence/v3.6/matched-706/README.md)

```bash
python3 evidence/v3.6/matched-706/recount.py
```

At 32 draws per input, mutating the direct model’s verified out-of-menu rewrites found 378 distinct rewrites, compared with 273 for the same eight model draws followed by original-only mutation and 252 for uniform mutation. [Pivot experiment and catalogue of model rewrites](evidence/v3.6/pivot-search-32/README.md)

The [five-budget tracker](evidence/v3.6/exploration-budgets/tables/budget-table.md) follows uniform mutation, direct RLVR, original-only continuation, fixed model pivots, and rolling expansion at 1, 4, 8, 16 and 32 draws. The [anonymous ACM paper draft](paper/paper.pdf) gives the design, results and related work. [Editable manuscript](paper/paper.tex) · [Tracker data and reproduction](evidence/v3.6/exploration-budgets/README.md)

## Replay the original experiments on CPU

From the repository root, run the following with Python 3.8 or later. It reads the compressed ledgers included in Git and checks their contents against the original digest and reported counts.

```bash
python3 scripts/replay_results.py
```

At eight draws on each of 649 held-out predicates, uniform mutation found 140 distinct verified rewrites, direct RLVR found 56, untuned Qwen found 47, and the SFT model with matched RLVR training found 4. At 32 allocated slots per input, the BM25 hybrid found 571 rewrites. A control given the same first sixteen proposals found 357 when its final mutations started at the original predicate. Both reached the same 253 inputs. [Per-arm results, budgets and replay instructions](docs/results.md)

## Run the v3.6 verifier

On Linux with Git, Bash, Python 3 and JDK 17, run the following. To build offline from a local checkout that contains the release, pass its directory to the first command.

```bash
scripts/acgn_fetch.sh
scripts/verifier_smoke.sh
```

The smoke test exercises CanDis canonicalization, the Alloy type checker, Pardinus/Kodkod with SAT4J, the ACGN Rewarder, and normalization. The search counts a distinct discovery per input only after excluding normalized copies, known teacher answers, repeats and rewrites already recognized by CanDis. Semantic evidence is bounded to scopes 3, 4 and 5 in the declared Alloy context. [Verifier and scope details](docs/verifier.md)

## Train and evaluate Qwen

The four-arm recipe pins the official Qwen3.5-4B revision and checks its weight shards. It includes the 706-update direct and SFT-initialized RLVR schedules, eight proposals per update, and 5,192 held-out attempts per arm. The GPU smoke mode runs both training lineages and scores all four arms on one input. The base model, generated checkpoints and intermediate outputs go into the experiment directory chosen by the caller. [Setup, corpus regeneration and commands](docs/replication.md)

The hybrid recipe rebuilds the training-only retrieval bank, continues RLVR with an extra reward for new verified rewrites outside the original mutation menu, and ranks demonstrations by BM25. The historical yield-ranker comparisons remain available for replay. A separate CPU path uses saved model text to exercise fresh v3.6 search and verification. [Hybrid and retrieval commands](docs/hybrid.md)

The repository also includes the feedback-selected LoRA mask, its training scores, and a CPU script that reconstructs the original edited adapter from the parent weights. [Ablation recipe and adapter fingerprints](docs/results.md#reconstruct-the-feedback-selected-lora-edit)

The code derived from ACGN retains its MIT license. The Qwen base model uses Apache License 2.0. Its license and copyright notice accompany the adapters. Dataset and third-party software provenance appear in the replication guide and the pinned ACGN checkout. [Code license](LICENSE) · [Qwen license](replication/adapters/LICENSE-Qwen.txt) · [Data and model sources](docs/replication.md)
