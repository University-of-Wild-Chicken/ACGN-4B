#!/usr/bin/env bash
# Run only the alternating arm. Reuse both evaluated single policies and jointly recheck the evidence.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/build/v3.7-next/python${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=7493
base="${1:-$PWD/build/v3.7-next/base}"
study="$PWD/evidence/v3.7/sft-mix"
work="$PWD/build/v3.7-next/sft-mix"
mkdir -p "$work"
exec 8>"$work/series.lock"
flock -n 8 || { echo 'Mixture already running' >&2; exit 1; }
if [[ ! -f "$study/design.json" ]]; then
    python -u scripts/v37_mix_search.py prepare
fi
for seed in 7497 7498 7499; do
    target="$study/seed-$seed/sft-mix"
    dir="$work/seed-$seed"
    if [[ -e "$target/SHA256SUMS" ]]; then
        CUDA_VISIBLE_DEVICES='' python -u scripts/v37_mix_search.py replay --base "$base" --seed "$seed"
    else
        mkdir -p "$dir"
        if [[ ! -e "$dir/sft-mix/summary.json" ]]; then
            python -u scripts/v37_mix_search.py run --seed "$seed" --base "$base" >"$dir/sft-mix.log" 2>&1
        fi
        CUDA_VISIBLE_DEVICES='' python -u scripts/v37_mix_search.py audit --seed "$seed" --base "$base"
    fi
done
export CUDA_VISIBLE_DEVICES=''
if [[ ! -f "$study/audit/SHA256SUMS" ]]; then
    python -u scripts/v37_mix_audit.py --native
fi
python -u scripts/v37_mix_audit.py
if [[ ! -f "$study/comparison/SHA256SUMS" ]]; then
    python -u scripts/v37_mix_compare.py --publish
fi
python -u scripts/v37_mix_compare.py
if [[ ! -f "$study/lineage.json" ]]; then
    python -u scripts/v37_mix_lineage.py --publish
fi
python -u scripts/v37_mix_lineage.py
if [[ -f "$study/SHA256SUMS" ]]; then
    (cd "$study" && sha256sum --quiet --check SHA256SUMS)
fi
