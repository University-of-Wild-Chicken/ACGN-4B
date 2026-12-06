# Inference checkpoints for the frontier experiment

These locally trained LoRA adapters target Qwen3.5-4B. The upstream model carries the 2026 Alibaba Cloud copyright notice and Apache License 2.0. [Upstream license and notice](LICENSE-Qwen.txt)

The inference adapters use the [pinned Qwen3.5-4B base](../qwen3.5-4b.json). The PEFT parameters contain 21.23 million trainable values in rank-16 adapters. The base model is acquired separately using the artifact model receipt. The generation scripts verify the adapter weights, adapter configuration and base receipt before inference.

| Adapter directory | Training | SHA-256 of adapter_model.safetensors |
| --- | --- | --- |
| `ordered/adapter` | Original direct RLVR, 706 updates | `1a49fdb4ded8118b7e8204d3706a4ea320f114a087d2512d8e93fd9794af0539` |
| `rloo/adapter` | Symmetric direct RLVR with KL, 706 updates | `72441ebdd86a1587fb0714dc29090f9b6fd5f358b8ff7535fa1d798499cde91f` |
| `escape-rloo/adapter` | Symmetric direct RLVR with KL and CanDis-escape correctness, 706 updates | `0e67048d14170dd48a4f0c39da3e6a093d50fb0dc08d77d7bcaa3b4ae87ddafe` |

Use the exact adapter directory for `--adapter` and the explicit local Qwen snapshot for `--base`. Each parent directory includes the training report consumed by the evaluator. The original reports record the measurement host's model path as provenance. Supplying `--base` selects the local model files on the replay machine.

The original public frontier smoke run loaded the ordered and all-verified RLOO adapters and completed a 32-slot search on one input with each. The receipt records its protocol digest alongside the full-run weight and configuration checks. [Inference smoke receipt](receipt.json)

The CanDis-escape checkpoint has a dedicated receipt for the weights, PEFT configuration and training report. Its training audit replayed all 5,648 completions against the native verifier. [Adapter receipt](../../evidence/v3.6/escape-training/protocol.json) · [Training evidence](../../evidence/v3.6/escape-training/README.md)

The earlier all-verified symmetric trajectory resumed from update 688. The saved ledger and optimizer state establish one completed run. Eight of 72 token sequences from its discarded nine-group tail changed when those groups were regenerated. Shipping the exact adapters allows downstream comparisons to start with the recorded weights. Sampling and elapsed time can still vary by hardware and runtime.
