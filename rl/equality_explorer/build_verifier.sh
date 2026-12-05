#!/usr/bin/env bash
# Usage: build_verifier.sh CANDIS_SOURCE_ROOT NEW_CLASSES_DIR
set -euo pipefail
[[ $# -eq 2 ]] || { echo 'usage: build_verifier.sh CANDIS_SOURCE_ROOT NEW_CLASSES_DIR' >&2; exit 2; }
root=$(realpath "$1")
classes=$(realpath -m "$2")
here=$(cd "$(dirname "$0")" && pwd)
mkdir -- "$classes"
# Compile the release parser and the source overlays before its binary adapter.
javac --release 17 -encoding UTF-8 -proc:none -cp "$root/lib/*" -d "$classes" \
    "$root/scripts/proven-rules/parser/CompUtil.java"
mapfile -d '' sources < <(find "$root/src" -name '*.java' -type f -print0 | sort -z)
javac --release 17 -encoding UTF-8 -proc:none -cp "$classes:$root/lib/*" \
    -d "$classes" "${sources[@]}"
javac --release 17 -encoding UTF-8 -proc:none -cp "$classes:$root/lib/*" -d "$classes" \
    "$here/FormulaShape.java" "$here/EqualityVerifier.java"
