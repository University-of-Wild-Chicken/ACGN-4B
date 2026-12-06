"""Continue after every remaining eligible spelling in the uncapped root menu has been checked."""

from dataclasses import replace
import gzip
import json
from pathlib import Path

from escape_full_root import totals
from frontier_meter import FIELDS
from replicate import digest, read
from residual_search import BUDGET, GPU_DRAWS, allocate
from rl.equality_explorer.discovery_audit import native_status
from rl.equality_explorer.open_novelty import classify


def load_rows(path):
    with gzip.open(path, "rt") as stream:
        return list(map(json.loads, stream))


def rejected_draw(proof, ordinal, row, reference):
    """Translate a native supplemental negative into the ordinary exact-verdict cache entry."""
    key = row["input_key"]
    verdict = proof["scope3"]
    norm = proof["normalized_candidate"]
    if (
        proof["input_key"] != key
        or proof["decision"] != "rejected"
        or norm is None
        or norm == reference["source"]
        or norm in reference["teachers"]
        or not verdict["typed"]
        or proof["unresolved"]
    ):
        raise ValueError("Expected a resolved, typed, nonteacher supplemental rejection")
    scope = classify(verdict, 0.0)
    if not scope["strict_accepted"]:
        reason = "scope3_rejected"
    elif not scope["novelty_eligible"] and verdict.get("canonical_status") != "CANONICAL_ERROR":
        reason = "candis"
    elif proof["scopes4_5"] and not native_status(proof["scopes4_5"]):
        reason = "larger_scope_rejected"
    else:
        raise ValueError("Full-menu rejection disagrees with native evidence")
    return dict(
        id=row["id"],
        input_key=key,
        ordinal=ordinal,
        candidate=proof["candidate"],
        stage="uncapped-root",
        typed=True,
        status=verdict["status"],
        reason=reason,
        discovery=False,
        possible_discovery=False,
        exclude_body=False,
        normalized_candidate=norm,
    )


def continue_screen(screen, directory):
    files = {"summary.json", "cost.json", "inventory.jsonl.gz", "native.jsonl.gz", "verified.jsonl.gz"}
    pinned = {}
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if name in pinned or name not in files or expected != digest(directory / name):
            raise ValueError("Changed complete-menu CPU artifact: " + name)
        pinned[name] = expected
    if set(pinned) != files:
        raise ValueError("Incomplete CPU census manifest")
    summary, cost = read(directory / "summary.json"), read(directory / "cost.json")
    if (
        summary["cpu_draws_sha256"] != screen.summary["draws_sha256"]
        or summary["cpu_protocol_sha256"] != screen.summary["protocol_sha256"]
        or summary["acgn_commit"] != screen.protocol["acgn"]
        or summary["cost"] != cost
        or any(summary[k] != screen.protocol[k] for k in ("schedule_sha256", "menu_sha256"))
    ):
        raise ValueError("Supplemental full-menu decisions belong to another CPU screen")
    inventory = load_rows(directory / "inventory.jsonl.gz")
    native = load_rows(directory / "native.jsonl.gz")
    confirmed, checked = totals(inventory, native, screen.references)
    if (
        confirmed != load_rows(directory / "verified.jsonl.gz")
        or any(summary[k] != v for k, v in checked.items())
        or any(sum(p["cost"][k] for p in native) != cost[k] for k in FIELDS)
    ):
        raise ValueError("Full-menu decisions or native cost totals do not reconcile")
    original = {r["input_key"]: r for r in screen.residual}
    if len(inventory) != len(original) or {r["input_key"]: r["id"] for r in inventory} != {
        k: r["id"] for k, r in original.items()
    }:
        raise ValueError("Wrong CPU residual in complete-menu census")
    extra_hits = {r["input_key"] for r in confirmed}
    residual = [r for r in screen.residual if r["input_key"] not in extra_hits]
    keys = [r["input_key"] for r in residual]
    prefix = {k: list(screen.prefix[k]) for k in keys}
    for proof in native:
        if proof["decision"] == "unresolved":
            raise ValueError("The complete-menu CPU run has an unresolved potential hit")
        key = proof["input_key"]
        if key in prefix:
            observations = prefix[key]
            observations.append(
                rejected_draw(proof, len(observations) + 1, original[key], screen.references[key])
            )
    full = dict(
        protocol={
            "full_root_native_sha256": pinned["native.jsonl.gz"],
            "full_root_inventory_sha256": pinned["inventory.jsonl.gz"],
            "full_root_summary_sha256": pinned["summary.json"],
            "full_root_verified_sha256": pinned["verified.jsonl.gz"],
            "full_root_cost_sha256": pinned["cost.json"],
            "supplemental_cache_entries": sum(len(p) - BUDGET for p in prefix.values()),
            "supplemental_cache_inputs": sum(len(p) > BUDGET for p in prefix.values()),
            "screen_runner_sha256": digest(Path(__file__)),
            "full_root_runner_sha256": summary["script_sha256"],
        },
        cost=dict(
            checked_spellings=len(native),
            discoveries=len(confirmed),
            inputs_hit=len(extra_hits),
            wall_s=cost["through_native_ledger_wall_s"],
            gpu_s=0.0,
            **{k: cost[k] for k in FIELDS}
        ),
    )
    return replace(
        screen, residual=residual, prefix=prefix, budgets=allocate(keys, GPU_DRAWS), full_root=full
    )
