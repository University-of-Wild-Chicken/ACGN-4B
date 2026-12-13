#!/usr/bin/env bash
# One supervised prefix replay, three new searches and the joint audit.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/build/v3.7-next/python${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=7493
base="${1:?Pinned Qwen3.5-4B snapshot required}"
scratch="$PWD/build/v3.7-next/sft-only"
study="$PWD/evidence/v3.7/sft-only"
mkdir -p "$scratch"
exec 8>"$scratch/series.lock"
flock -n 8 || { echo "A series is already running" >&2; exit 1; }
if [[ ! -e "$study/training/sft-only/SHA256SUMS" ]]; then
    if [[ ! -e "$scratch/restore/work" ]]; then
        python -u scripts/v37_sft_restore.py --base "$base" >"$scratch/restore.log" 2>&1 || {
            grep -Fxq 'ValueError: SFT parameters differ from original Arm B' "$scratch/restore.log" || exit 1
        }
    fi
    if [[ -e "$study/training/sft-only/SHA256SUMS" ]]; then
        echo "Exact match recovered. This archive is for the separately registered matched replica." >&2
        exit 1
    fi
    # Do not accept a partial run or any unrelated error.
    grep -Fxq 'ValueError: SFT parameters differ from original Arm B' "$scratch/restore.log"
    python -u scripts/v37_sft_replica.py --publish-matched-replica
fi
python -u scripts/v37_sft_replica.py
if [[ ! -e "$study/SHA256SUMS" ]]; then
    python -u scripts/v37_sft_search.py prepare --matched-replica
    python -u scripts/v37_sft_search.py series --base "$base" --matched-replica
    python -u scripts/v37_sft_audit.py --native
fi
python -u scripts/v37_sft_audit.py
