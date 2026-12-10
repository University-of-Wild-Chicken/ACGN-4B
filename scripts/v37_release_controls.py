#!/usr/bin/env python3
"""Confirm the version change in the exact verifier used by the search, with a positive and negative control."""
import argparse
import json
from pathlib import Path
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl.equality_explorer.verifier import Verifier
from rl.equality_explorer.verifier_build import file_sha, verify_build

CONTEXT = "sig S0 {} sig S1, S2, S3 in S0 {}"
CASES = [
    ("set_difference_absorption", "(S1-S2)+S2=S3", "S1+S2=S3", "BOUNDED_EQUIVALENT"),
    ("different_subtrahend", "(S1-S2)+S3=S3", "S1+S3=S3", "COUNTEREXAMPLE"),
]
VERSIONS = {
    "v3.6": (ROOT / "build", "canonical-alloy-pipeline-v42-guarded-image-membership"),
    "v3.7": (ROOT / "build/v3.7", "canonical-alloy-pipeline-v45-projected-support"),
}
DEFAULT = ROOT / "evidence/v3.7/full-menu-multiseed/release-controls.json"


def controls():
    results = {}
    for version, (build, pipeline) in VERSIONS.items():
        release = ROOT / ".deps" / ("acgn-" + version)
        classes = build / "verifier/classes"
        native = verify_build(classes, build / "normalizer", release)
        lock = native["build"]["acgn"]
        if lock["tag"] != version:
            raise ValueError("Unexpected native build")
        checks = {}
        with Verifier(classes, release) as verifier:
            for case, source, candidate, status in CASES:
                answer = verifier.score(CONTEXT, source, candidate)
                expected_equal = (
                    case == "set_difference_absorption" and version == "v3.7"
                )
                if not (
                    answer["status"] == status
                    and answer["pipeline"] == pipeline
                    and answer["canonical_equal"] is expected_equal
                    and answer["command_rules"] == []
                ):
                    raise ValueError(f"{version} control {case} failed: {answer}")
                if case == "set_difference_absorption" and not (
                    answer["positive_sat"]
                    and answer["negative_sat"]
                    and answer["rewarder_score"] == 1
                ):
                    raise ValueError(
                        "The positive control lacked independent equivalence evidence"
                    )
                if (
                    case == "different_subtrahend"
                    and answer.get("counterexample") is not True
                ):
                    raise ValueError("The negative control lacked a counterexample")
                checks[case] = dict(
                    source=source,
                    candidate=candidate,
                    evidence={
                        k: answer[k]
                        for k in (
                            "status",
                            "source_ast_sha256",
                            "candidate_ast_sha256",
                            "source_canonical",
                            "candidate_canonical",
                            "canonical_equal",
                            "command_rules",
                            "rewarder_score",
                            "positive_sat",
                            "negative_sat",
                            "counterexample",
                            "scope",
                            "bitwidth",
                        )
                    },
                )
        sources = {
            p: subprocess.check_output(
                ["git", "-C", str(release), "rev-parse", "HEAD:" + p], text=True
            ).strip()
            for p in ("src", "lib", "scripts/proven-rules/parser/CompUtil.java")
        }
        results[version] = dict(
            lock=lock,
            pipeline=pipeline,
            context=CONTEXT,
            cases=checks,
            release_source_objects=sources,
            build_receipt_sha256=file_sha(build / "verifier/build.json"),
        )
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--output", type=Path, help="Write the native controls to a new receipt"
    )
    args = cli.parse_args()
    result = controls()
    if args.output:
        args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    elif json.loads(DEFAULT.read_text()) != result:
        raise SystemExit("Native controls differ from the archived version comparison")
    print(
        "Release-specific canonicalization, SAT, and Rewarder controls passed for v3.6 and v3.7"
    )
