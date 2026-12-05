#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo 'Usage: bash build_normalizer.sh CANDIS_SOURCE_ROOT NEW_BUILD_DIRECTORY' >&2
  exit 2
fi
release=$(realpath "$1")
out=$(realpath -m "$2")
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$out"
mkdir "$out/classes" "$out/source"
cp "$here/FormulaShape.java" "$here/RewriteNormalizer.java" "$here/rewrite_normalizer.py" "$out/source/"
javac --release 17 -cp "$release/lib/*" -d "$out/classes" "$out/source/RewriteNormalizer.java" "$out/source/FormulaShape.java"
python3 - "$out" "$release" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
out, release = map(Path,sys.argv[1:])
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
receipt = dict(complete=True,profile="bounded-conjunction-carrier-v1-with-temporal-repeat",
               bounds=[dict(scope=k,bitwidth=min(k,4),maxseq=k) for k in (3,4,5)],solver="sat4j",
               code_sha256={p.name:digest(p) for p in (out/"source").iterdir()},
               classes_sha256={p.relative_to(out).as_posix():digest(p) for p in (out/"classes").rglob("*.class")},
               jars_sha256={p.name:digest(p) for p in (release/"lib").glob("*.jar")})
(out/"build.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
PY
