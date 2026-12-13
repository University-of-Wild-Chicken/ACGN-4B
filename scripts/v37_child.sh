#!/usr/bin/env bash
# Continue from the archived SFT parent, evaluate only the child, then jointly audit all six ledgers.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/build/v3.7-next/python${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=7493
base="${1:-$PWD/build/v3.7-next/base}"
study="$PWD/evidence/v3.7/sft-rlvr"
scratch="$PWD/build/v3.7-next/sft-rlvr"
mkdir -p "$scratch"
exec 8>"$scratch/training.lock"
flock -n 8 || { echo "A continuation is already running" >&2; exit 1; }
if [[ ! -f "$study/design.json" ]]; then
    python -u scripts/v37_child_train.py prepare
fi
if [[ ! -f "$study/training/sft-rlvr/SHA256SUMS" ]]; then
    python -u scripts/v37_child_train.py train --base "$base"
fi
python -u scripts/v37_child_train.py audit --base "$base"
if [[ ! -f "$study/training-audit/SHA256SUMS" ]]; then
    CUDA_VISIBLE_DEVICES='' python -u scripts/v37_child_credit.py --native --base "$base"
fi
CUDA_VISIBLE_DEVICES='' python -u scripts/v37_child_credit.py
if [[ ! -f "$study/audit/SHA256SUMS" ]]; then
    python -u scripts/v37_next_search.py prepare --study "$study"
    # Run in registered seed order. Retain the study's narrow fallback on 7498.
    # The normal series driver replays prompts, seals these and runs 7499.
    for seed in 7497 7498; do
        folder="$scratch/seed-$seed"
        mkdir -p "$folder"
        if [[ ! -e "$folder/sft-rlvr/summary.json" ]]; then
            if [[ "$seed" == 7498 ]]; then
                python -u scripts/v37_child_recovery.py run --base "$base" >"$folder/sft-rlvr.log" 2>&1
            else
                python -u scripts/v37_next_search.py run --study "$study" --base "$base" --work "$scratch" \
                    --arm sft-rlvr --seed "$seed" >"$folder/sft-rlvr.log" 2>&1
            fi
        fi
    done
    python -u scripts/v37_next_search.py series --study "$study" --base "$base" --work "$scratch"
    CUDA_VISIBLE_DEVICES='' python -u scripts/v37_child_audit.py --native
fi
if [[ -f "$study/recovery/incident.json" ]]; then
    python -u scripts/v37_child_recovery.py verify
fi
CUDA_VISIBLE_DEVICES='' python -u scripts/v37_child_audit.py
if [[ ! -f "$study/comparison/SHA256SUMS" ]]; then
    python -u scripts/v37_child_compare.py --publish
fi
python -u scripts/v37_child_compare.py
if [[ -f "$study/SHA256SUMS" ]]; then
    (cd "$study" && sha256sum --quiet --check SHA256SUMS)
fi
