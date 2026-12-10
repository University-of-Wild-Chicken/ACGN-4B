#!/usr/bin/env python3
"""Fingerprint interrupted search histories and compare each one with the official complete trajectory."""

import argparse
import gzip
import itertools
import json
from hashlib import sha256
from pathlib import Path

from audit_pivot32 import file_hash, read, require, rows, write
from multiseed_ledger import derive
from v37_audit_native import COMMIT, STUDY

STRICT_RUNNER = "c195f5dfd9e23e13ffa02a5aa06e70f873c2d5bd61a16ab257498dc7e562cba9"
RECOVERING_RUNNER = "07fdc59a7070445b8b4eb27e8b9e1263c3bedcb3d9aa9ae89df6409f887b8e7d"
POLICY = "4ae10182c51ad47ab72a3d6d78d7558868e1a14f6a4c7c06ae9596f438c63f6f"

# Everything not listed is compared, including prompt/mask hashes, token bodies, RNG streams,
# normalized keys, AST and CanDis hashes, polarity tests, rewards, parentage and search decisions.
COST = {
    "wall_s",
    "gpu_s",
    "cumulative_gpu_s",
    "cumulative_wall_s",
    "cumulative_sat_calls",
    "inclusive_cumulative_wall_s",
    "inclusive_cumulative_gpu_s",
    "sat_calls",
    "alloy_commands",
    "rewarder_sat_calls",
    "rewarder_alloy_commands",
}
BATCH_TIME = {"gpu_s", "batch_gpu_s", "batch_decoder_wall_s"}


def action(event):
    value = {k: v for k, v in event.items() if k not in COST}
    if value.get("generation"):
        value["generation"] = {
            k: v for k, v in value["generation"].items() if k not in BATCH_TIME
        }
    if value.get("verification"):
        value["verification"] = {
            k: v for k, v in value["verification"].items() if k != "id"
        }
    return sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def capture(study, directory, name):
    source = directory / "draws.partial.gz"
    protocol = read(directory / "protocol.json")
    require(
        protocol["acgn"] == COMMIT
        and protocol["arm"] == "rloo-all"
        and protocol["seed"] == 7495,
        "Wrong interrupted arm",
    )
    out = study / "recovery"
    out.mkdir(exist_ok=True)
    lines = []
    probes = 0
    for d in rows(source):
        lines.append(action(d))
        probes += d["stage"] == "model"
    require(
        lines and not (directory / "summary.json").exists(),
        "Expected an incomplete attempt",
    )
    payload = ("\n".join(lines) + "\n").encode()
    content = sha256(payload).hexdigest()
    fingerprints = f"7495-rloo-actions-{content}.sha256.gz"
    dest = out / fingerprints
    if dest.exists():
        require(
            gzip.decompress(dest.read_bytes()) == payload, "Changed fingerprint payload"
        )
    else:
        dest.write_bytes(gzip.compress(payload, mtime=0))
    receipt = {
        "attempt": name,
        "arm": "rloo-all",
        "seed": 7495,
        "acgn": COMMIT,
        "completed_slots": len(lines),
        "completed_neural_draws": probes,
        "through_last_completed_event": {
            k: d[k]
            for k in [
                "inclusive_cumulative_wall_s",
                "cumulative_wall_s",
                "inclusive_cumulative_gpu_s",
                "cumulative_gpu_s",
                "cumulative_sat_calls",
            ]
        },
        "failed_attempt_sha256": file_hash(source),
        "protocol_sha256": file_hash(directory / "protocol.json"),
        "allocation_sha256": file_hash(directory / "allocation.json"),
        "fingerprint_file": fingerprints,
        "fingerprint_gzip_sha256": file_hash(dest),
        "actions_sha256": content,
        "last_event": {
            k: d[k] for k in ["input_key", "ordinal", "residual_slot", "stage", "seed"]
        },
        "exclusions": {
            "cost_fields": sorted(COST),
            "decoder_timing_fields": sorted(BATCH_TIME),
            "verification_transport_fields": ["id"],
        },
    }
    target = out / f"7495-rloo-prefix-{name}.json"
    if target.exists():
        require(read(target) == receipt, "Changed failed-attempt receipt")
    else:
        write(target, receipt)
    return receipt


def check_prefix(study, attempts, official):
    folder = study / "recovery"
    out = []
    for path in attempts:
        old = read(path)
        full = folder / old["fingerprint_file"]
        require(
            file_hash(full) == old["fingerprint_gzip_sha256"],
            "Changed failed prefix fingerprints",
        )
        payload = gzip.decompress(full.read_bytes())
        require(
            sha256(payload).hexdigest() == old["actions_sha256"],
            "Different failed prefix",
        )
        marks = payload.decode().splitlines()
        points = len(marks)
        require(
            points == old["completed_slots"] and points < len(official),
            "Partial attempt equals or exceeds official run",
        )
        replay = official[:points]
        require(
            all(action(d) == mark for d, mark in zip(replay, marks, strict=True)),
            "Registered actions differ before interruption",
        )
        require(
            sum(d["stage"] == "model" for d in replay) == old["completed_neural_draws"],
            "Different prefix budget",
        )
        require(
            old["allocation_sha256"]
            == file_hash(study / "seed-7495/rloo-all/allocation.json"),
            "Input allocation changed during recovery",
        )
        out.append(
            {
                "attempt": old["attempt"],
                "matching_slots": points,
                "matching_neural_draws": old["completed_neural_draws"],
                "actions_sha256": old["actions_sha256"],
            }
        )
    return out


def audit(study):
    folder = study / "recovery"
    witness = read(folder / "7495-rloo-independent-witness.json")
    target = (witness["input_key"], witness["candidate"])
    probes = witness["checks"]
    for bound in ("3/3", "4/4", "5/4"):
        q = probes[bound]
        require(
            q["solver"] == "sat4j"
            and (q["scope"], q["bitwidth"]) == tuple(map(int, bound.split("/")))
            and q["mismatch"] is True
            and q["source"] != q["candidate"]
            and q["assignments"],
            "Absent negative witness at registered bounds",
        )
    all_arms = {}
    prefixes = []
    for path in sorted(study.glob("seed-*/*/draws.jsonl.gz")):
        data = list(rows(path))
        summary = read(path.parent / "summary.json")
        protocol = read(path.parent / "protocol.json")
        require(
            file_hash(path) == summary["draws_sha256"]
            and len(data) == 20768
            and sum(d["stage"] == "model" for d in data) == 5192,
            "Unmatched recovered arm budget",
        )
        hits = [d for d in data if (d["input_key"], d["candidate"]) == target]
        keys = [
            d
            for d in data
            if d["input_key"] == target[0]
            and d["normalized_candidate"] == witness["normalized_candidate"]
        ]
        recoveries = [d for d in data if (d.get("verification") or {}).get("recovery")]
        for d in recoveries:
            v = d["verification"]
            require(
                v["status"] == "COUNTEREXAMPLE"
                and v["typed"] is True
                and not v["accepted"]
                and v["counterexample"] is True
                and v["correctness_reward"] == 0
                and v["counterexample_instance"]
                and not d["discovery"]
                and not d["possible_discovery"]
                and not d["promoted"]
                and v["scope"] == v["bitwidth"] == v["maxseq"] == 3
                and v["solver"] == "sat4j"
                and v["recovery"] == "strict-double-timeout-concrete-mismatch"
                and len(v["strict_timeout_attempts"]) == 2
                and all(
                    a["status"] == "TIMEOUT"
                    and a["typed"] is True
                    and a["seconds"] >= 59.5
                    for a in v["strict_timeout_attempts"]
                )
                and v["canonical_status"] == "TIMEOUT"
                and protocol["multiseed_runner_sha256"] == RECOVERING_RUNNER
                and protocol["model_metadata"]["strict_timeout_recovery_sha256"]
                == v["recovery_policy_sha256"]
                == POLICY,
                "Unsafe timeout adjudication",
            )
        label = f"{path.parent.parent.name}/{path.parent.name}"
        if label == "seed-7495/rloo-all":
            require(
                len(hits) == 1
                and all(
                    d["status"] == "COUNTEREXAMPLE"
                    and not d["discovery"]
                    and d["stage"] == "pivot"
                    and d["residual_slot"] == 51
                    and d["ordinal"] == 83
                    and d["seed"] == derive(7495, "frontier-distinct-v1", target[0], 83)
                    for d in hits
                ),
                "Failed slot was skipped or credited",
            )
            prefix_files = sorted(folder.glob("7495-rloo-prefix-attempt*.json"))
            require(prefix_files, "Missing failed prefix")
            prefixes = check_prefix(study, prefix_files, data)
        all_arms[label] = {
            "slots": len(data),
            "neural_draws": summary["model_draws"],
            "exact_interrupted_proposal_occurrences": len(hits),
            "normalized_interrupted_proposal_occurrences": len(keys),
            "negative_recoveries": len(recoveries),
            "max_consecutive_event_interval_s": max(
                b["cumulative_wall_s"] - a["cumulative_wall_s"]
                for a, b in itertools.pairwise(data)
            ),
            "recovered_slots": [
                {
                    "id": d["id"],
                    "ordinal": d["ordinal"],
                    "stage": d["stage"],
                    "normalized_candidate": d["normalized_candidate"],
                }
                for d in recoveries
            ],
            "draws_sha256": summary["draws_sha256"],
        }
    require(len(all_arms) == 6, "Waiting for complete arms")
    return {
        "acgn": COMMIT,
        "prefix_comparisons": prefixes,
        "arms": all_arms,
        "native_witness_sha256": file_hash(
            folder / "7495-rloo-independent-witness.json"
        ),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, default=STUDY)
    cli.add_argument("--capture", type=Path)
    cli.add_argument("--attempt", choices=("attempt1", "attempt2", "attempt3"))
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.capture:
        require(args.attempt, "Supply an attempt label")
        receipt = capture(args.study, args.capture, args.attempt)
        print(receipt["completed_slots"], receipt["actions_sha256"])
    else:
        result = audit(args.study)
        target = args.study / "recovery/7495-rloo-prefix-comparison.json"
        if args.write:
            write(target, result)
        else:
            require(result == read(target), "Recovered arm comparison changed")
        print(result["prefix_comparisons"])
