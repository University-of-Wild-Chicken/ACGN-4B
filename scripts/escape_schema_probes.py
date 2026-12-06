#!/usr/bin/env python3
"""Check how frozen CanDis handles isolated spellings of the independently proved schemas."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from audit_pivot32 import COMMIT, ROOT, equivalent, outside, require
from escape_families.cohort import java_worker
from replicate import CLASSES, NORMALIZER, RELEASE, SEMANTIC
from rl.equality_explorer import transfer_check
from rl.equality_explorer.score_exclusion import checked_native
from rl.equality_explorer.verifier import Verifier
from rl.equality_explorer.verifier_build import verify_build

CONTEXT = "sig S0 {}\nsig S1 in S0 {}\nsig S2 in S0 {}\nsig S3 in S0 {}\n"
GUARDS = {"S1": "lone", "S2": "some"}
CONDITIONAL = "equalityFromLoneAndSome"
CASES = {
    "differenceExchange": ("(S1 - S3) in S2", "(S1 - S2) in S3"),
    "equalityAsInclusions": ("S1 = S2", "(S1 in S2) and (S2 in S1)"),
    "inclusionAsEmptyDifference": ("S1 in S2", "no (S1 - S2)"),
    "disjointAsPointwiseExclusion": ("no (S1 & S2)", "all V0 : S1 | V0 not in S2"),
    "existsAbsorbedByNonempty": ("(some V0 : S1 | V0 in S2) or some S1", "some S1"),
    "changeAbsorbedDisjunct": (
        "(some V0 : S1 | V0 in S2) or some S1",
        "(some V0 : S1 | V0 in S3) or some S1",
    ),
    "nonemptyGuardOnUniversal": (
        "(some S1) implies (all V0 : S1 | V0 in S2)",
        "all V0 : S1 | V0 in S2",
    ),
    "implicationAsDisjunction": ("(some S1) implies (some S2)", "(not (some S1)) or (some S2)"),
    "universalAsNoCounterexample": ("all V0 : S1 | V0 in S2", "no V0 : S1 | not (V0 in S2)"),
    CONDITIONAL: ("S1 = S2", "S2 in S1"),
}


def guarded_context(guards):
    context = CONTEXT
    for signature, condition in guards.items():
        context = context.replace(f"sig {signature} in", f"{condition} sig {signature} in")
    return context


def audit(lean):
    proof_path = ROOT / "proofs/EscapeLaws.lean"
    require("sorry" not in proof_path.read_text(), "Unproved theorem")
    expected = {
        x.split()[1] for x in proof_path.read_text().splitlines() if x.startswith("theorem ")
    }
    require(expected == set(CASES), "Missing a native probe or a Lean theorem")
    with tempfile.TemporaryDirectory() as tmp:
        expanded = Path(tmp) / "Audit.lean"
        expanded.write_text(
            proof_path.read_text()
            + "".join(f"\n#print axioms EscapeLaws.{name}" for name in CASES)
            + "\n"
        )
        proof = subprocess.run(
            [str(lean), str(expanded)], check=True, text=True, capture_output=True
        )
        require(
            "sorryAx" not in proof.stdout and all(name in proof.stdout for name in CASES),
            "Incomplete Lean check",
        )
    version = subprocess.check_output([str(lean), "--version"], text=True).strip()
    verify_build(CLASSES, NORMALIZER, RELEASE)
    result = {}
    with tempfile.TemporaryDirectory() as tmp, Verifier(CLASSES, RELEASE, 60) as verifier:
        wider = transfer_check.Worker(transfer_check.build(tmp, RELEASE), 60)
        try:
            for name, (src, dst) in CASES.items():
                context = guarded_context(GUARDS) if name == CONDITIONAL else CONTEXT
                row = dict(id=name, context=context, source=src, candidate=dst)
                v = checked_native(verifier, row, dst, SEMANTIC)
                bound = wider.check(row)["checks"]
                require(
                    equivalent(v, 3)
                    and v["accepted"] is True
                    and v["rewarder_score"] == 1
                    and [c["scope"] for c in bound] == [4, 5]
                    and all(equivalent(c, c["scope"]) for c in bound),
                    f"Isolated theorem failed native nonvacuous verification: {name}",
                )
                if v.get("canonical_equal") is True or v.get("command_rules"):
                    tag = "recognized"
                elif outside(v):
                    tag = "escaped"
                else:
                    tag = "undetermined"
                result[name] = dict(
                    context=context,
                    source=src,
                    candidate=dst,
                    isolated_candis=tag,
                    scope3=v,
                    scopes4_5=bound,
                )
        finally:
            wider.close()
    relaxed = {}
    with tempfile.TemporaryDirectory() as tmp, java_worker(Path(tmp)) as request:
        for removed in GUARDS:
            kept = {sig: mult for sig, mult in GUARDS.items() if sig != removed}
            context = guarded_context(kept)
            source, candidate = CASES[CONDITIONAL]
            counterexample = request(
                id=removed,
                context=context,
                source=source,
                candidate=candidate,
                scope=3,
                bitwidth=3,
                deadline=30,
            )
            require(
                counterexample.get("mismatch") is True
                and counterexample["source"] != counterexample["candidate"],
                f"No witness that {GUARDS[removed]} {removed} is needed",
            )
            relaxed[removed] = dict(context=context, counterexample=counterexample)
    return dict(
        acgn=COMMIT,
        lean_version=version,
        proof_sha256=hashlib.sha256(proof_path.read_bytes()).hexdigest(),
        lean_axioms=proof.stdout.splitlines(),
        context=CONTEXT,
        probes=result,
        removed_multiplicity_assumptions=relaxed,
        interpretation="CanDis verdicts are for these generic overlapping-subset signatures and exact surfaces. "
        "Nine Lean theorems require no multiplicity assumptions. The tenth requires "
        "lone S1 and some S2, and generalizes to arbitrary sets of tuples.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lean", type=Path, default=Path("lean"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.write_text(json.dumps(audit(args.lean), indent=2, sort_keys=True) + "\n")
