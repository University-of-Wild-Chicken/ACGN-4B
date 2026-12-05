#!/usr/bin/env bash
# Run the real parser, CanDis, SAT4J and Rewarder on CPU without model weights.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
scripts/verifier_build.sh
release="$root/.deps/acgn-v3.6"
output=$(mktemp -d "$root/build/.verifier-smoke.XXXXXXXX")
trap 'rm -rf -- "$output"' EXIT
python3 -m rl.equality_explorer.check_verifier build/verifier/classes "$release" > "$output/verdicts.jsonl"
python3 - "$release" "$output" <<'PY'
from pathlib import Path
import json
import os
import subprocess
import sys

from rl.equality_explorer import transfer_check, vocab
from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer

release, scratch = map(Path, sys.argv[1:])
rows = [json.loads(line) for line in (scratch / "verdicts.jsonl").read_text().splitlines()]
cases = {r["case"]:r for r in rows}
with RewriteNormalizer("build/normalizer", release) as norm:
    ctx = "sig S0 {} sig S1 in S0 {}"
    simple = norm.normalize(ctx, "some S1")
    repeated = norm.normalize(ctx, "(some S1) and (some (S1 & S0))")
    assert simple["normalized_sha256"] == repeated["normalized_sha256"]
    assert norm.normalize(ctx, "eventually some S1")["temporal_repeat"]

worker = transfer_check.Worker(transfer_check.build(scratch, release), timeout=30)
try:
    for name in ("canonical_difference", "counterexample"):
        case = cases[name]
        result = worker.check(case)
        assert [c["scope"] for c in result["checks"]] == [4, 5]
        assert all(c["status"] == case["status"] and c["solver"] == "sat4j" for c in result["checks"]), result
finally:
    worker.close()

# An independent semantic probe can supply SAT/Rewarder evidence when CanDis
# fails. A null membership never counts as a confirmed outside-CanDis rewrite.
case = cases["counterexample"]
request = {k:case[k] for k in ("id","context","source","candidate")}
cp = os.pathsep.join(("build/semantic/classes", "build/verifier/classes", str(release / "lib" / "*")))
proc = subprocess.run(["java", "-Dorg.slf4j.simpleLogger.defaultLogLevel=error", "-cp", cp, "explorer.SemanticVerifier"],
                      input=json.dumps(request) + "\n", text=True, capture_output=True, check=True, timeout=40)
event, answer = map(json.loads, proc.stdout.splitlines())
assert event["event"] == "typed" and answer["status"] == "COUNTEREXAMPLE"
assert answer["canonical_equal"] is None and "command_rules" not in answer and answer["counterexample_instance"]

counts = {k:len([t for t in vocab.tokens() if t.startswith(k) and t[1:].isdigit()]) for k in "SFV"}
assert counts == {"S":128, "F":128, "V":256}, counts
print(json.dumps(dict(release="v3.6", commit="444c4079f8b67f2d4940ed660662fef755d70487",
                      pipeline=cases["dual"]["pipeline"], solver="sat4j",
                      scope3_cases=len(rows), checked_scopes=[3,4,5], rewarder=cases["canonical_difference"]["rewarder_score"],
                      masked_slots=counts, parser_terminals=vocab.check_inventory(release / "lib/alloy.jar")), sort_keys=True))
PY
