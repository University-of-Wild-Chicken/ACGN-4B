#!/usr/bin/env bash
# Populate a clean, sparse dependency, using the published repo or a local Git object store.
set -euo pipefail
version=v3.6
lock_file=acgn.json
if [[ "${1:-}" == "--v3.7" ]]; then
  version=v3.7
  lock_file=acgn-v3.7.json
  shift
fi
[[ $# -le 1 ]] || { echo 'Usage: scripts/acgn_fetch.sh [--v3.7] [LOCAL_ACGN_GIT_REPO]' >&2; exit 2; }
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
mapfile -t lock < <(python3 - "$root/deps/$lock_file" <<'PY'
import json, sys
lock = json.load(open(sys.argv[1]))
print(*(lock[key] for key in ('url', 'tag', 'tag_object', 'commit')), sep='\n')
PY
)
source=${1:-${lock[0]}}
deps="$root/.deps"
target="$deps/acgn-$version"
validate() {
  local dir=$1
  [[ $(git -C "$dir" rev-parse "refs/tags/${lock[1]}") == "${lock[2]}" && $(git -C "$dir" rev-parse HEAD) == "${lock[3]}" ]] || { echo 'Frozen ACGN tag or commit mismatch' >&2; exit 1; }
  [[ -f "$dir/lib/alloy.jar" && -f "$dir/alloy4fun-augmented/correct_ast_diff_canonical_equiv.json" && -d "$dir/classified-data" ]] || { echo 'Incomplete ACGN checkout' >&2; exit 1; }
  [[ -z $(git -C "$dir" status --porcelain --untracked-files=all) ]] || { echo 'Frozen ACGN checkout is dirty' >&2; exit 1; }
}
if [[ -e "$target" ]]; then
  validate "$target"
else
  mkdir -p -- "$deps"
  temp=$(mktemp -d "$deps/.acgn-fetch.XXXXXXXX")
  trap 'rm -rf -- "$temp"' EXIT
  if [[ $# == 1 ]]; then
    # Local clones hard-link immutable objects and ignore the source working tree.
    git clone --local --single-branch --branch "${lock[1]}" --no-checkout -- "$(realpath -- "$source")" "$temp/repo"
  else
    git clone --depth 1 --filter=blob:none --single-branch --branch "${lock[1]}" --no-checkout -- "$source" "$temp/repo"
  fi
  git -C "$temp/repo" sparse-checkout set --no-cone '/LICENSE' '/lib/' '/src/' '/scripts/proven-rules/parser/CompUtil.java' '/classified-data/' '/alloy4fun-augmented/correct_ast_diff_canonical_equiv.json'
  GIT_LFS_SKIP_SMUDGE=1 git -C "$temp/repo" -c advice.detachedHead=false checkout --detach "${lock[3]}"
  validate "$temp/repo"
  mv -T -- "$temp/repo" "$target"
fi
printf '%s\n' "$target"
