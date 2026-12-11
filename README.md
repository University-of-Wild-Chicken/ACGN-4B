# ACGN-4B

**Finding equivalences beyond an Alloy canonicalizer with local language models, multi-hop symbolic search, and formal law lifting.**

ACGN-4B investigates what still escapes a mature Alloy canonicalizer (**frozen ACGN/CanDis v3.6**, commit `444c4079f8b67f2d4940ed660662fef755d70487`), whether a local four-billion-parameter model (`Qwen3.5-4B`, rank-16 NF4 QLoRA) can supply off-menu starting points ("pivots") where symbolic search stalls, how many discoveries lift to reusable formal laws, and how scarce GPU inference should be routed alongside zero-GPU symbolic search.

> **Start here:** [Anonymous ACM paper (`paper/paper.pdf`)](paper/paper.pdf) · [Documentation index (`docs/README.md`)](docs/README.md) · [Lean 4 law proofs (`proofs/EscapeLaws.lean`)](proofs/EscapeLaws.lean) · [Pinned ACGN dependency](deps/acgn.json)

The matched residual-search replication uses **CanDis v3.7** (commit `f80b6012`). It repeats the CPU screen on all 649 predicates and evaluates both fixed Qwen adapters on the 409 remaining inputs. [v3.7 results and native evidence](evidence/v3.7/full-menu-multiseed/results.md) · [Pinned release](deps/acgn-v3.7.json)

A follow-up trained both RLOO policies from untuned Qwen3.5-4B for 706 updates with v3.7 verifier feedback, then repeated the same 409-input comparison. [Training and held-out results](evidence/v3.7/trained-multiseed/results.md) · [Reproduction guide](docs/v37-trained-rloo.md)

---

## Headline Results (Frozen ACGN/CanDis v3.6)

All evaluations share **649 held-out Alloy predicates** (`lts` and `trash`: **303 human Alloy4Fun**, **346 synthetic**). Every credited rewrite must parse, type-check, differ from the input and known teacher answers after normalization, trigger explicit CanDis v3.6 disagreement, pass SAT4J equivalence and polarity-witness checks at scopes 3–5, and receive ACGN Rewarder credit.

### 1. All-Input Search vs. CPU-First Residual Routing

| Pipeline / Policy | Cohort / Budget | Surviving Rewrites | Inputs Hit / 649 | Human Hit / 303 | Wall Time | GPU Stream (s) | Evidence |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Symbolic, 1-hop (no repeats) | All 649 @ 32 slots | 282 | 208 | 72 | 7.7 min | 0 | [Frontier results](evidence/v3.6/frontier/results.md) |
| Symbolic, multi-hop (no repeats) | All 649 @ 32 slots | 1,065 | 208 | 72 | 10.2 min | 0 | [Frontier results](evidence/v3.6/frontier/results.md) |
| Hybrid, BM25 frontier (ordered) | All 649 @ 32 slots | 1,110 | 250 | 105 | 50.0 min | 2,321 | [Frontier results](evidence/v3.6/frontier/results.md) |
| **CPU-only two-stage screen** | Multi-hop + 29 s full-root | **1,100** | **243** | **87** | **10.8 min** | **0** | [CPU audit](evidence/v3.6/full-menu-406/cpu-audit/summary.json) |
| **CPU-first + RLOO (all-sampled)** | 5,192 probes on 406 misses (seed 7493) | **1,402** | **293** | **121** | **49.0 min** | **2,145** | [406-input results](evidence/v3.6/full-menu-406/results.md) |
| **CPU-first + Escape RLOO (all-sampled)** | 5,192 probes on 406 misses (seed 7493) | **1,478** | **302** | **125** | **48.9 min** | **2,133** | [406-input results](evidence/v3.6/full-menu-406/results.md) |

* **Strict Pareto dominance:** Exhausting zero-GPU symbolic search first and redirecting all 5,192 neural probes onto the **406 CPU misses** (with all-sampled token blocking, cutting neural typed repeats from **59.0% → 37–38%**) beats the all-input frontier hybrid simultaneously on inputs reached (+43 to +52), human inputs (+16 to +20), surviving rewrites (+292 to +368), wall time, and GPU seconds.
* **Pre-registered three-seed replication (`7494`–`7496` on the 406 CPU misses):** The single-seed Escape RLOO lead on seed 7493 (`+76` rewrites) **did not replicate consistently**—averaging **297.7 vs. 292.0** surviving rewrites (`+5.7`, 95% CI `[-36.7, +46.7]`) and **32.7 vs. 35.0** human inputs (`-2.3`, 95% CI `[-6.7, +2.3]`), swamped by heavy-tailed mutation bursts (`-8, -25, +47`). Across those three fresh seeds, however, standard RLOO reached **63 of 216** human CPU misses (**71** across both checkpoints), pushing cumulative human coverage with CPU (87) past half of the Alloy4Fun cohort (**150–158 / 303**). [Multi-seed report](evidence/v3.6/full-menu-multiseed/results.md) · [Statistical analysis](evidence/v3.6/full-menu-multiseed/statistical-results.md)

### 2. Rule Generalization, Lean 4 Proofs & the Cardinality Wraparound Trap

Auditing the **666** frontier hybrid-only and human neural off-menu pairs (185 inputs, 151 Alloy4Fun parents) with Z3 first-order queries, CanDis `StructuralAntiUnifier`, Lean 4, and larger-scope (`8/3`, `8/4`, `16/4`) stress tests showed:

* **404 unconditional** (non-guard) and **160 declaration-dependent** equivalences discharged by unbounded Z3 proofs, plus **55 vacuous-guard** variants isolated.
* **32 declaration-free** (60 pairs / 37 parents) and **4 declaration-guarded** (9 pairs / 6 parents) multi-parent schemas proved by anti-unification, with representative arbitrary-arity laws mechanized in [proofs/EscapeLaws.lean](proofs/EscapeLaws.lean).
* **99% bounded cardinality trap:** Larger-scope checks refuted **24 / 24** cardinality-bearing pairs in the 666-pair audit and **121 / 122** cardinality spellings across the six fresh multi-seed runs (`no R ↔ #R = 0` wrapping modulo 8 and 16 under Alloy's signed bitwidths). [Escape-family catalog](evidence/v3.6/escape-families/results.md) · [Human pivot diagnosis](docs/human-pivots.md)

---

## Quick Start (CPU Verification, No GPU Required)

Verify archived SHA-256 receipts, recount the matched 706-update comparison, replay the pre-registered three-seed statistics, and check the historical archive using Git, Python 3.9+, and GNU `sha256sum`:

```bash
git clone https://github.com/University-of-Wild-Chicken/ACGN-4B.git
cd ACGN-4B

# 1. Verify frozen evidence manifests
(cd evidence/v3.6/frontier && sha256sum -c SHA256SUMS)
(cd evidence/v3.6/full-menu-406 && sha256sum -c SHA256SUMS)
(cd evidence/v3.6/full-menu-multiseed && sha256sum -c SHA256SUMS)

# 2. Offline CPU recounts (no JVM or GPU needed)
python3 evidence/v3.6/matched-706/recount.py
python3 scripts/fullmenu_multiseed_statistics.py | cmp - evidence/v3.6/full-menu-multiseed/statistics.json
python3 scripts/replay_results.py
```

To build and smoke-test the pinned **ACGN v3.6 JVM verifier** (requires Linux, Git, Bash, Python 3, and JDK 17; pass a local ACGN checkout path to `acgn_fetch.sh` for offline setup):

```bash
scripts/acgn_fetch.sh
scripts/verifier_smoke.sh
```

The repository ships the three measured LoRA inference adapters (`ordered`, `rloo`, `escape-rloo` in [replication/adapters/](replication/adapters/README.md)); download the pinned `Qwen/Qwen3.5-4B` base snapshot separately for live GPU generation or training ([docs/replication.md](docs/replication.md)).

---

## Documentation Guide

See [docs/README.md](docs/README.md) for the full reading roadmap. Guides are grouped by task:

### Findings & Diagnostic Studies
* [docs/escape-search.md](docs/escape-search.md) — End-to-end CanDis escape study: rule families, CPU-first residual search (441 and 406 inputs), Escape RLOO, cardinality refutations, and three-seed replication.
* [docs/human-pivots.md](docs/human-pivots.md) — Gate-by-gate attrition explaining why CanDis v3.6 absorbed 171/187 equivalent human draws and why wrapper stripping accounted for 19/48 synthetic pivots.
* [docs/escape-families.md](docs/escape-families.md) — Methodology and CPU Z3/JVM reproduction for the 666-pair unbounded classification, anti-unification, and stress battery.
* [docs/results.md](docs/results.md) — Historical pre-v3.6 archive (`9551f35d`), CPU ledger replay, retrieval comparisons, and feedback-selected LoRA edit reconstruction.

### Setup, Verification & Reproduction
* [docs/verifier.md](docs/verifier.md) — Frozen ACGN v3.6 build inventory, five discovery gates, bounded scopes, and conservative normalization.
* [docs/replication.md](docs/replication.md) — GPU/Python environment setup, pinned Qwen3.5-4B acquisition, corpus regeneration, and the matched four-arm 706-update recipe.
* [docs/symmetric-rlvr.md](docs/symmetric-rlvr.md) — Symmetric leave-one-out RLVR + KL training (`all-verified` vs. `candis-escape`), evaluation, and independent audit packaging.
* [docs/hybrid.md](docs/hybrid.md) — Live BM25 frontier-conditioned search, token-trie masking, training-bank rebuilding, and historical retrieval replays.
* [docs/full-menu-406-run.md](docs/full-menu-406-run.md) — Reproducing the two-stage CPU sweep and full 5,192-draw neural reallocation on the 406 CPU misses.
* [docs/full-menu-multiseed-run.md](docs/full-menu-multiseed-run.md) — Reproducing the pre-registered three-seed replication (`7494`–`7496`) and prompt/mask replay audit.
* [CanDis v3.7 matched search](evidence/v3.7/full-menu-multiseed/results.md) — Repeated CPU screen and three matched residual-search seeds using the fixed v3.6-trained adapters. [Reproduction guide](docs/v37-replication.md)

---

## Repository Layout

| Path | Contents |
| --- | --- |
| [`paper/`](paper/README.md) | Anonymous ACM `sigconf` LaTeX source, evidence-driven table/figure generators, `Makefile`, and compiled [`paper.pdf`](paper/paper.pdf). |
| [`docs/`](docs/README.md) | Structured guides covering verification, findings, law lifting, training, and reproduction. |
| [`rl/`](rl/) | Core QLoRA/RLVR trainer, verifier JVM bridges, conservative normalizer, mutation menus, trie decoder, BM25 retrieval, and unit tests. |
| [`scripts/`](scripts/) | Experiment runners, SAT4J/CUDA metering, residual/multi-seed harnesses, escape-family Z3/anti-unifier auditors, and replay scripts. |
| [`proofs/`](proofs/EscapeLaws.lean) | Arbitrary-arity Lean 4 proofs for representative CanDis escape laws. |
| [`replication/`](replication/) | Masked corpus/schedules, pinned Qwen3.5-4B manifest, and the three measured LoRA inference adapters ([`adapters/`](replication/adapters/README.md)). |
| [`evidence/`](evidence/) | Hash-sealed v3.6 experiment ledgers (`matched-706`, `pivot-search-32`, `exploration-budgets`, `frontier`, `escape-families`, `escape-study`, `escape-training`, `full-menu-406`, `full-menu-multiseed`) and historical archives. |
| [`deps/acgn.json`](deps/acgn.json) | Pinned upstream ACGN v3.6 tag (`5628736d`) and commit (`444c4079`). |

---

## Licenses & Provenance

* Code derived from ACGN retains its MIT license ([LICENSE](LICENSE)).
* The Qwen3.5-4B base model uses Apache License 2.0; its license and copyright notice accompany the bundled adapters ([replication/adapters/LICENSE-Qwen.txt](replication/adapters/LICENSE-Qwen.txt)).
* Dataset provenance (Alloy4Fun and NoviceAlloyStudy classified submissions) and third-party software details are documented in [docs/replication.md](docs/replication.md) and the pinned ACGN checkout.
