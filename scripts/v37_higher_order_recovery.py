"""Replay the full interrupted run, retaining the existing typed-unsupported rule on fallback."""

import argparse
import ast
import gzip
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from audit_pivot32 import ROOT, canonical, file_hash, read, require, rows, write
from rl.equality_explorer.verifier import SKOLEMIZATION_ERROR
import v37_next_search as search
import v37_timeout

HARD = ROOT / "evidence/v3.7/hard-residual"
WORK = ROOT / "build/v3.7-next/hard-residual"
ARM = "hard-b"
SEED = 7499
OUT = HARD / "recovery"
RAW = WORK / "seed-7499/hard-b.raw"
LOG = WORK / "seed-7499/hard-b.log"
DRIVER = Path(__file__)
EXPECTED = (
    "40bcc5f931e9527b13b4ff31",
    "2216efa9a1cad32eca4606a06f4203f5a790dfdbb9a020b23da636fe5805ea64",
    "50c4824c3440f5dc61d636860b11e10712b0352721ed71415c3856203f7e41e8",
)
ORIGINAL_GUARD = v37_timeout.guard_frontier


def matches(row, v):
    """The canonicalizer threw *before* the existing solver-side unsupported check."""
    pinned = v.get("pinned_candis_error", {})
    return (
        (row["id"], v.get("source_ast_sha256"), v.get("candidate_ast_sha256"))
        == EXPECTED
        and v.get("status") == "SOLVER_ERROR"
        and v.get("detail") == SKOLEMIZATION_ERROR
        and v.get("canonical_status") == pinned.get("status") == "CANONICAL_ERROR"
        and pinned.get("detail")
        == "IllegalStateException: A bound variable occurrence has incompatible declaration type evidence"
        and v.get("typed") is True
        and v.get("accepted") is False
        and v.get("syntax_reward") == v.get("reward") == 0.1
        and v.get("scope") == v.get("bitwidth") == v.get("maxseq") == 3
        and v.get("correctness_reward") == 0
        and v.get("rewarder_score") is None
        and v.get("canonical_equal") is None
        and all(
            v.get(k) == pinned.get(k)
            for k in (
                "id",
                "typed",
                "source_ast_sha256",
                "candidate_ast_sha256",
                "accepted",
                "correctness_reward",
            )
        )
        and not any(
            k in v
            for k in [
                "solver",
                "command_rules",
                "counterexample",
                "positive_sat",
                "negative_sat",
                "recovery",
            ]
        )
    )


def guarded(engine):
    local = ORIGINAL_GUARD(engine).__init__.__globals__
    strict = local["checked_native"]
    require(strict is v37_timeout.checked_with_counterexample, "Wrong timeout guard")

    def verify(verifier, row, text, semantic):
        v = strict(verifier, row, text, semantic)
        if matches(row, v):
            return dict(
                v,
                status="HIGHER_ORDER_UNSUPPORTED",
                fallback_original_status=v["status"],
                fallback_guard_sha256=file_hash(DRIVER),
            )
        return v

    local["checked_native"] = verify
    return engine


def fingerprint(path, count=None):
    h = sha256()
    draws = total = 0
    with gzip.open(path, "rb") as f:
        for line in f:
            if count is not None and total >= count:
                break
            d = json.loads(line)
            rec = [
                d[k]
                for k in (
                    "input_key",
                    "ordinal",
                    "stage",
                    "seed",
                    "candidate",
                    "normalized_candidate",
                    "discovery",
                    "possible_discovery",
                    "parent_slot",
                    "typed",
                )
            ]
            if d["stage"] == "model":
                draws += 1
                rec.extend(
                    d["generation"][k]
                    for k in ("token_ids", "prompt_sha256", "blocked_tokens_sha256")
                )
            total += 1
            h.update(canonical(rec) + b"\n")
    return dict(slots=total, neural=draws, sha256=h.hexdigest())


def register():
    OUT.mkdir(exist_ok=True)
    detail = LOG.read_text().splitlines()[-1]
    verdict = ast.literal_eval(detail.split(EXPECTED[0] + ": ", 1)[1])
    require(matches(dict(id=EXPECTED[0]), verdict), "Unexpected failure")
    partial = RAW / "draws.partial.gz"
    data = dict(
        seed=SEED,
        arm=ARM,
        design_sha256=file_hash(HARD / "design.json"),
        error=detail,
        failed_prefix=fingerprint(partial),
        original_protocol_sha256=file_hash(RAW / "protocol.json"),
        original_driver_sha256=file_hash(search.DRIVER),
        timeout_guard_sha256=file_hash(Path(v37_timeout.__file__)),
        wrapper_sha256=file_hash(DRIVER),
        solver_guard_sha256=file_hash(ROOT / "rl/equality_explorer/verifier.py"),
        decision="Preserve exact typed unsupported semantics on this specific canonical-error fallback. Charge one slot. No SAT determination, correctness, promotion, possibility or replacement draw. No change to the timeout guard.",
        restart="Discard the incomplete arm after recording its prefix digest. Start the entire preassigned arm from its original seed and require matching generation, endpoints, promotions and masks for the entire saved prefix. All other arms remain intact.",
        deletion_ledger={
            str(p.relative_to(ROOT)): dict(bytes=p.stat().st_size, sha256=file_hash(p))
            for p in [*sorted(RAW.iterdir()), LOG]
        },
    )
    path = OUT / "incident.json"
    if path.exists():
        require(data == read(path), "Changed incident")
    else:
        write(path, data)
    print(data["failed_prefix"], flush=True)


def verify():
    folder = WORK / "seed-7499" / ARM
    c = read(OUT / "incident.json")
    require(
        file_hash(DRIVER) == c["wrapper_sha256"]
        and file_hash(HARD / "design.json") == c["design_sha256"],
        "Recovery drift",
    )
    trace = folder / "draws.jsonl.gz"
    prefix = fingerprint(trace, c["failed_prefix"]["slots"])
    require(prefix == c["failed_prefix"], "Seed replay diverged")
    hits = []
    for d in rows(trace):
        v = d.get("verification") or {}
        if v.get("fallback_guard_sha256"):
            require(
                v["status"] == "HIGHER_ORDER_UNSUPPORTED"
                and v["fallback_original_status"] == "SOLVER_ERROR"
                and matches(d, dict(v, status="SOLVER_ERROR"))
                and not (d["discovery"] or d["possible_discovery"] or d["promoted"])
                and not d.get("scopes4_5")
                and v["fallback_guard_sha256"] == c["wrapper_sha256"],
                "Unsafe adjudication",
            )
            hits.append(
                {
                    k: d[k]
                    for k in (
                        "input_key",
                        "id",
                        "ordinal",
                        "residual_slot",
                        "candidate",
                        "stage",
                        "verification",
                    )
                }
            )
    require(len(hits) == 1, "Expected one exact typed-unsupported fallback")
    result = dict(
        verified_prefix=prefix, draws_sha256=file_hash(trace), unsupported=hits
    )
    path = OUT / "replay.json"
    if path.exists():
        require(read(path) == result, "Recovery receipt drift")
    else:
        write(path, result)
    print("Verified full matching prefix and one unsupported slot", flush=True)


def run(base):
    import sys

    c = read(OUT / "incident.json")
    require(
        c["wrapper_sha256"] == file_hash(DRIVER)
        and c["design_sha256"] == file_hash(HARD / "design.json"),
        "Recovery drift",
    )
    with (
        patch.object(v37_timeout, "guard_frontier", guarded),
        patch.object(
            sys,
            "argv",
            [
                str(search.DRIVER),
                "run",
                "--arm",
                ARM,
                "--seed",
                str(SEED),
                "--study",
                str(HARD),
                "--base",
                str(base),
                "--work",
                str(WORK),
            ],
        ),
    ):
        search.main()
    verify()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "run", "verify"))
    cli.add_argument("--base", type=Path, default=ROOT / "build/v3.7-next/base")
    args = cli.parse_args()
    if args.action == "register":
        register()
    elif args.action == "run":
        run(args.base)
    else:
        verify()
