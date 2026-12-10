#!/usr/bin/env bash
# Compile the frozen v3.7 release without replacing the archived v3.6 workers.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
release="$root/.deps/acgn-v3.7"
out="$root/build/v3.7"
if [[ ! -d "$release" ]]; then scripts/acgn_fetch.sh --v3.7; fi
# Validate the requested lock even when another registered tag is available.
python3 - "$release" <<'PYLOCK'
import json, sys
from pathlib import Path
from rl.equality_explorer.verifier_build import release_identity
if release_identity(Path(sys.argv[1])) != json.loads(Path("deps/acgn-v3.7.json").read_text()):
    raise SystemExit("Unexpected dependency for the v3.7 study")
PYLOCK
check=(python3 -m rl.equality_explorer.verifier_build)
if [[ -e "$out/verifier/build.json" ]]; then
  "${check[@]}" verify "$release" "$out"
  exit 0
fi
mkdir -p "$out"
stage=$(mktemp -d "$out/.toolchain.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
for name in verifier semantic normalizer; do
  [[ ! -e "$out/$name" ]] || { echo "Incomplete v3.7 build at $out/$name" >&2; exit 1; }
done
mkdir -p "$stage/verifier" "$stage/semantic/classes"
here="$root/rl/equality_explorer"
bash "$here/build_verifier.sh" "$release" "$stage/verifier/classes"
javac --release 17 -proc:none -encoding UTF-8 -cp "$stage/verifier/classes:$release/lib/*" -d "$stage/semantic/classes" "$here/SemanticVerifier.java"
bash "$here/build_normalizer.sh" "$release" "$stage/normalizer"
"${check[@]}" record "$release" "$stage"
"${check[@]}" verify "$release" "$stage"
for name in semantic normalizer verifier; do mv -T "$stage/$name" "$out/$name"; done
echo "Built frozen v3.7 verifier and normalizer in $out"
