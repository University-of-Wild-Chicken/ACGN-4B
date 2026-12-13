# SFT-only replica on the 409 CanDis v3.7 CPU misses

The original pre-RLVR checkpoint was overwritten during training. The supervised replica started from the identical initializer and used all 10,926 expert targets in the identical order with the original prompts and masks. It stopped after 2,732 supervised optimizer steps. The checkpoint was sealed before the first held-out draw. No further RLVR updates were run.

The first forward pass matched. The gradient norm changed from 4.907731533050537 to 4.907841205596924. Step two loss changed from 1.1649935661105935 to 1.164821939730863. This is consistent with CUDA BF16 backward nondeterminism. Training variation remains part of any difference between the SFT replica and B.

| Checkpoint | SHA-256 |
|---|---|
| Original parent tensors | `b0ba9e27dd4ebc686a300cb4331edca7c281143286d377a021f15e0e886a99e1` |
| Replica tensors | `12eea0f50b94352e795782e6cca8adcc5b7a11bef4717866558df01605dfcf77` |
| Saved replica safetensors file | `79b8b4005a0602a9c76de464255982272e4fab09fd4b80861710d5ab244b881a` |

The tensor digest hashes sorted names, dtypes, shapes and tensor bytes. The last row hashes the serialized file. [Training receipt](training/sft-only/report.json) and [adapter](training/sft-only/adapter/) are preserved.

## Matched results

All three search seeds were previously used for the four reference policies. Only SFT-only was newly sampled. Each run used the sealed 409-input allocation of 5,192 neural and 15,576 symbolic slots. Human inputs have denominator 217. The filter requires a Z3 proof without the Phase 1 artifacts. Direct pivots count first promotions by the model. Repeats are measured among typed neural outputs, including prior CPU history.

| Seed | Policy | Typed | Repeats | Pairs | Direct | Humans | Human pivots | Filtered | Wall s | SAT | CUDA s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7497 | Untuned | 57.61% | 37.21% | 281 | 73 | 34 | 42 | 52 | 2016.0 | 31,681.0 | 1854.5 |
| 7497 | Standard | 64.14% | 38.05% | 338 | 89 | 34 | 65 | 67 | 2302.3 | 33,909.0 | 2139.2 |
| 7497 | Hard A | 68.74% | 39.06% | 358 | 81 | 38 | 48 | 46 | 2237.4 | 36,814.0 | 2055.5 |
| 7497 | Hard B | 83.67% | 53.78% | 696 | 185 | 84 | 129 | 247 | 2227.0 | 46,177.0 | 2016.5 |
| 7497 | SFT-only replica | 46.34% | 29.01% | 861 | 331 | 147 | 216 | 713 | 3175.3 | 52,655.0 | 2862.1 |
| 7498 | Untuned | 57.53% | 38.97% | 254 | 60 | 28 | 35 | 30 | 2132.4 | 29,935.0 | 1966.9 |
| 7498 | Standard | 63.60% | 37.37% | 284 | 75 | 26 | 42 | 55 | 2280.9 | 31,280.0 | 2127.7 |
| 7498 | Hard A | 67.66% | 40.56% | 312 | 77 | 32 | 47 | 92 | 2348.2 | 34,809.0 | 2058.6 |
| 7498 | Hard B | 83.96% | 53.45% | 633 | 188 | 69 | 115 | 351 | 2233.8 | 48,914.0 | 2024.4 |
| 7498 | SFT-only replica | 46.98% | 28.04% | 913 | 333 | 141 | 211 | 773 | 2863.9 | 54,114.0 | 2584.6 |
| 7499 | Untuned | 57.99% | 38.19% | 334 | 67 | 26 | 33 | 67 | 2137.9 | 34,950.0 | 1956.0 |
| 7499 | Standard | 63.42% | 37.93% | 260 | 67 | 30 | 43 | 64 | 2504.2 | 31,743.0 | 2309.4 |
| 7499 | Hard A | 68.84% | 40.35% | 290 | 65 | 26 | 34 | 76 | 2419.3 | 36,712.0 | 2232.0 |
| 7499 | Hard B | 83.59% | 53.62% | 581 | 147 | 68 | 93 | 294 | 2477.1 | 46,521.0 | 2240.4 |
| 7499 | SFT-only replica | 47.84% | 28.22% | 925 | 377 | 148 | 254 | 798 | 2694.2 | 56,321.0 | 2425.3 |

Each credited surface required fresh native disagreement with CanDis v3.7 and SAT4J equivalence with polarity witnesses at scopes 3–5. Explicit cardinality on either endpoint also required 8/3, 8/4 and 16/4. Any refuted alias vetoes its input and normalized key. The replay logged 1 timeout recoveries and 3 borderline spellings. Unresolved claims earn no credit.

## Paired estimates

Pointwise 95% percentile intervals use 10,000 paired resamples of human parents with their variants, keeping all seeds and checkpoints together. They do not cover training variation.

| Policy or contrast | Humans | Human pivots | Filtered | Pairs |
|---|---:|---:|---:|---:|
| Untuned | 29.3 [22.3, 37.0] | 36.7 [27.3, 46.7] | 49.7 [30.3, 72.3] | 289.7 [223.7, 361.3] |
| Standard | 30.0 [22.3, 38.0] | 50.0 [35.7, 65.7] | 62.0 [37.3, 90.3] | 294.0 [225.7, 367.3] |
| Hard A | 32.0 [24.3, 40.0] | 43.0 [32.0, 55.0] | 71.3 [45.7, 100.3] | 320.0 [245.0, 400.0] |
| Hard B | 73.7 [64.3, 83.0] | 112.3 [96.0, 129.3] | 297.3 [245.7, 353.3] | 636.7 [544.0, 731.7] |
| SFT-only replica | 145.3 [135.0, 155.3] | 227.0 [205.7, 248.7] | 761.3 [665.7, 862.0] | 899.7 [792.3, 1016.0] |
| Hard B minus SFT-only replica | -71.7 [-85.0, -58.3] | -114.7 [-140.3, -89.3] | -464.0 [-555.0, -376.7] | -263.0 [-382.7, -140.3] |
| SFT-only replica minus Untuned | 116.0 [104.0, 128.0] | 190.3 [168.0, 212.7] | 711.7 [614.7, 813.3] | 610.0 [490.0, 734.7] |
| SFT-only replica minus Standard | 115.3 [102.3, 128.0] | 177.0 [152.7, 201.3] | 699.3 [603.3, 799.0] | 605.7 [493.3, 724.0] |
| SFT-only replica minus Hard A | 113.3 [100.0, 126.3] | 184.0 [160.3, 208.0] | 690.0 [593.3, 790.0] | 579.7 [461.3, 705.0] |

[Plan](design.json) · [Replay](audit/summary.json) · [Cost curves](audit/resource-curves.jsonl.gz) · [Strict novelty](../followup-controls/README.md)
