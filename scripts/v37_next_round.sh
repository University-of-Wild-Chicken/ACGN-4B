#!/usr/bin/env bash
# Ordered study runner. Use a clean directory for new evidence, or verify the existing seals.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/build/v3.7-next/python${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=7493
base="${1:?Pass the pinned Qwen3.5-4B snapshot as argument 1}"
jobs="${JOBS:-4}"
study="$PWD/evidence/v3.7"
temp="$PWD/build/v3.7-next"
mkdir -p "$temp"
exec 9>"$temp/next-round.lock"
flock -n 9 || { echo "Another next-round coordinator is running" >&2; exit 1; }
function stage() {
    printf '\n[%s] %s\n' "$(date -u +%FT%TZ)" "$*"
    python -u "scripts/$1.py" "${@:2}"
}
function verified_study() {
    if [[ ! -f "$study/$1/SHA256SUMS" ]]; then return 1; fi
    (cd "$study/$1" && sha256sum --quiet --check SHA256SUMS) || exit 1
}
function evaluate_search() {
    local name="$1"
    if ! verified_study "$name"; then
        stage v37_next_search prepare --study "$study/$name"
        stage v37_next_search series --study "$study/$name" --base "$base" --work "$temp/$name"
        stage v37_next_report "$study/$name"
    fi
}
function run_training() {
    local arm="$1" common=(--study "$study/hard-residual" --base "$base" --arm "$1")
    local work="$temp/hard-residual/training/$arm"
    if ! verified_study "hard-residual/training/$arm"; then
        stage v37_hard_train check "${common[@]}"
        if [[ -f "$work/checkpoint.pt" ]]; then
            stage v37_hard_train train --resume "${common[@]}"
        elif [[ -e "$work" ]]; then
            echo "Unsealed training attempt needs investigation: $work" >&2
            exit 1
        else
            stage v37_hard_train train "${common[@]}"
        fi
    fi
    stage v37_hard_train audit "${common[@]}"
}
stage v37_next_native
stage v37_laws --replay
stage v37_escape_lean --check-lean
stage v37_embargo
evaluate_search untuned-residual
if ! verified_study hard-screen; then stage v37_hard_screen --native --jobs "$jobs"; fi
stage v37_hard_screen
if ! verified_study hard-proposals; then stage v37_hard_proposals --base "$base"; fi
stage v37_hard_proposals
expert_args=(--proposals "$study/hard-proposals" --base "$base" --jobs "$jobs")
if ! verified_study hard-experts; then stage v37_hard_experts --native "${expert_args[@]}"; fi
stage v37_hard_experts "${expert_args[@]}"
stage v37_hard_design
run_training hard-a
run_training hard-b
stage v37_hard_credit_audit
evaluate_search hard-residual
if ! verified_study diagnostic-feedback; then
    stage v37_diagnostic prepare
    stage v37_diagnostic covariates --base "$base"
    stage v37_diagnostic series --base "$base"
    stage v37_diagnostic check
    stage v37_next_report "$study/diagnostic-feedback"
fi
for name in untuned-residual hard-residual diagnostic-feedback; do
    stage v37_next_report "$study/$name"
done
printf '\nVerified all four studies and their dependencies.\n'
