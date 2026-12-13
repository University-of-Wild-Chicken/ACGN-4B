"""Apply the frozen higher-order rejection rule to the one observed fallback in child seed 7498."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

from audit_pivot32 import ROOT, file_hash, read, require, rows, write
from v37_child_train import ARM, BUILD, CHILD
import v37_higher_order_recovery as recovery
import v37_next_search as search
import v37_timeout

SEED = 7498
EXPECTED = (
    "8fe4cb75997aa438935d9336",
    "cb3a0f0fd194853310aea009fb824a5879c1e7b20b4704573ec7da4484e9e505",
    "aa6546b387a1ec04030543eb4afd34f5d6947a791f815c4d22054a62bc8bd128",
)
GUARD = "fbc11798a74c7568c88789bd2ecde4a3d8c3cd90f3b184a9648af4e93f291c9c"
WORK = BUILD / ARM
FOLDER = WORK / f"seed-{SEED}" / ARM
RAW = FOLDER.with_suffix(".raw")
OUT = CHILD / "recovery"


def scope():
    require(file_hash(Path(recovery.__file__)) == GUARD, "Changed higher-order guard")
    return patch.multiple(
        recovery,
        HARD=CHILD,
        WORK=WORK,
        ARM=ARM,
        SEED=SEED,
        OUT=OUT,
        RAW=RAW,
        LOG=FOLDER.with_suffix(".log"),
        DRIVER=Path(__file__),
        EXPECTED=EXPECTED,
    )


def register():
    require(not OUT.exists(), "Already registered")
    proto = read(RAW / "protocol.json")
    require(
        proto["seed"] == SEED
        and proto["model_metadata"]["adapter_sha256"]
        == read(CHILD / "policies.json")["policies"][ARM]["adapter_sha256"],
        "Wrong interrupted arm",
    )
    with scope():
        recovery.register()
    tail = list(rows(RAW / "draws.partial.gz"))[-1]
    write(
        OUT / "prefix-cost.json",
        dict(
            guard_sha256=GUARD,
            through_last_completed_slot={
                k: tail[k]
                for k in (
                    "inclusive_cumulative_wall_s",
                    "inclusive_cumulative_gpu_s",
                    "cumulative_sat_calls",
                )
            },
            stopped="The failed service exited. Main PID was zero, its control group was gone and no search or verifier descendants remained.",
        ),
    )


def verify(folder):
    receipt = read(OUT / "incident.json")
    require(
        receipt["wrapper_sha256"] == file_hash(Path(__file__))
        and receipt["design_sha256"] == file_hash(CHILD / "design.json")
        and receipt["seed"] == SEED
        and receipt["arm"] == ARM,
        "Recovery drift",
    )
    trace = folder / "draws.jsonl.gz"
    prefix = recovery.fingerprint(trace, receipt["failed_prefix"]["slots"])
    require(prefix == receipt["failed_prefix"], "Search prefix changed")
    hits = []
    with scope():
        for d in rows(trace):
            v = d.get("verification") or {}
            if "fallback_guard_sha256" not in v:
                continue
            require(
                v["fallback_guard_sha256"] == receipt["wrapper_sha256"]
                and v["status"] == "HIGHER_ORDER_UNSUPPORTED"
                and v["fallback_original_status"] == "SOLVER_ERROR"
                and recovery.matches(d, dict(v, status="SOLVER_ERROR"))
                and not (
                    d["promoted"] or d["discovery"] or d["possible_discovery"] or d.get("scopes4_5")
                ),
                "Unsupported expression credited",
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
    require(len(hits) == 1, "Expected a single unsuccessful fallback")
    obj = dict(verified_prefix=prefix, draws_sha256=file_hash(trace), unsupported=hits)
    path = OUT / "replay.json"
    if folder == FOLDER and not path.exists():
        write(path, obj)
    require(read(path) == obj, "Changed replay evidence")
    print("Verified one uncredited fallback and the full prefix", prefix, flush=True)


def run(base):
    if (OUT / "incident.json").exists():
        require(
            read(OUT / "incident.json")["wrapper_sha256"] == file_hash(Path(__file__)), "Changed wrapper"
        )
    argv = [
        str(search.DRIVER),
        "run",
        "--arm",
        ARM,
        "--seed",
        str(SEED),
        "--study",
        str(CHILD),
        "--work",
        str(WORK),
        "--base",
        str(base),
    ]
    with scope(), patch.object(v37_timeout, "guard_frontier", recovery.guarded), patch.object(
        sys, "argv", argv
    ):
        search.main()
    if (OUT / "incident.json").exists():
        verify(FOLDER)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("register", "run", "verify"))
    p.add_argument("--base", type=Path, default=BUILD / "base")
    args = p.parse_args()
    if args.action == "register":
        register()
    elif args.action == "run":
        run(args.base)
    else:
        verify(CHILD / f"seed-{SEED}" / ARM)
