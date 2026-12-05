#!/usr/bin/env bash
# Build all runtime workers from the frozen ACGN dependency in a fresh staging directory.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
release="$root/.deps/acgn-v3.6"
out="$root/build"
if [[ ! -d "$release" ]]; then scripts/acgn_fetch.sh; fi
check=(python3 -m rl.equality_explorer.verifier_build)
"${check[@]}" check-release "$release"
if [[ -f "$out/verifier/build.json" ]]; then
  "${check[@]}" verify "$release" "$out"
  echo "Verified existing v3.6 toolchain in $out"
  exit 0
fi
mkdir -p -- "$out"
stage=$(mktemp -d "$out/.toolchain.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
for name in verifier semantic normalizer; do
  [[ ! -e "$out/$name" ]] || { echo "Existing incomplete build: $out/$name" >&2; exit 1; }
done
mkdir -p -- "$stage/verifier" "$stage/semantic/classes"
here="$root/rl/equality_explorer"
bash "$here/build_verifier.sh" "$release" "$stage/verifier/classes"
javac --release 17 -proc:none -encoding UTF-8 -cp "$stage/verifier/classes:$release/lib/*" -d "$stage/semantic/classes" "$here/SemanticVerifier.java"
bash "$here/build_normalizer.sh" "$release" "$stage/normalizer"
"${check[@]}" record "$release" "$stage"
"${check[@]}" verify "$release" "$stage"
for name in normalizer semantic verifier; do
  mv -T -- "$stage/$name" "$out/$name"
done
echo "Built frozen v3.6 verifier and normalizer in $out"
