"""Independent schedule, exclusion, and promotion replay for the paired search-seed study."""

from collections import Counter, defaultdict
from hashlib import sha256
import json

from audit_pivot32 import COMMIT, decision, file_hash, read, require
from escape_baseline import load_draws
from fullmenu406_verify import STUDY

NAMES = ("rloo-all", "escape-all")
SEEDS = (7494, 7495, 7496)
NEURAL_SLOTS = (1, 2, 9, 10, 17, 18, 25, 26, 33, 34, 41, 45, 49)
SEALED_FILES = {
    "allocation.json",
    "draws.jsonl.gz",
    "protocol.json",
    "summary.json",
    "prompt-audit.json",
}


def derive(seed, namespace, *parts):
    payload = ":".join(map(str, (seed, namespace, *parts))).encode()
    return int.from_bytes(sha256(payload).digest()[:8], "little") % (2**63)


def manifest(directory, expected):
    lines = (directory / "SHA256SUMS").read_text().splitlines()
    entries = dict(line.split("  ", 1)[::-1] for line in lines)
    require(
        len(entries) == len(lines) and set(entries) == set(expected),
        f"Wrong sealed files in {directory}",
    )
    require(
        all(file_hash(directory / name) == h for name, h in entries.items()),
        f"Changed evidence in {directory}",
    )
    return entries


def protocol_checks(directory, name, seed, receipts, plan, historical=STUDY):
    p = read(directory / "protocol.json")
    old = read(historical / name / "protocol.json")
    summary, records = load_draws(directory)
    hashes = manifest(directory, SEALED_FILES)
    audit = read(directory / "prompt-audit.json")
    require(p["arm"] == summary["arm"] == audit["arm"] == name, "Different method")
    require(
        audit["complete"]
        and audit["draws_sha256"] == hashes["draws.jsonl.gz"]
        and audit["cpu_draws_sha256"] == receipts["cpu_draws_sha256"]
        and audit["neural_draws"] == 5192
        and audit["repeated_bodies"] == 0,
        "Missing live-prompt and mask audit",
    )
    require(
        summary["complete_dataset"]
        and p["acgn"] == COMMIT
        and p["cohort"] == p["all_residual"] == 406
        and p["budget"] == 5192
        and p["batch_size"] == 8
        and p["cpu_budget"] == 32,
        "Incomplete or changed cohort",
    )
    require(all(p[k] == v for k, v in receipts.items()), "Warm handoff differs")
    require(
        p["allocation_sha256"] == hashes["allocation.json"] == plan["allocation_sha256"]
        and p["schedule_sha256"] == plan["source_schedule_sha256"],
        "Changed allocation or input order",
    )
    for field in (
        "menu_sha256",
        "references_sha256",
        "verifier_sha256",
        "normalizer_sha256",
    ):
        require(p[field] == old[field], "Different ground truth or gates")
    meta, base = p["model_metadata"], old["model_metadata"]
    for field in (
        "condition",
        "base_revision",
        "base_receipt_sha256",
        "adapter_sha256",
        "adapter_updates",
        "adapter_algorithm",
        "adapter_training_groups",
        "adapter_report_sha256",
        "retrieval",
        "bank_sha256",
        "decoder_sha256",
        "retrieval_sha256",
        "prompt_builder_sha256",
        "model_loader_sha256",
        "packages",
        "temperature",
        "context",
        "horizon",
        "pivot_reserve",
        "exclusion",
        "correctness_policy",
        "eos_ids",
    ):
        require(
            meta[field] == base[field],
            f"Changed {name} model or decode setting: {field}",
        )
    require(
        meta["adapter_sha256"] == plan["adapter_sha256"][name]
        and meta["exclusion"] == "all-sampled",
        "Wrong adapter or blocking rule",
    )
    require(
        p["seed"] == seed and p.get("allocation_seed") == 7493,
        "Different search or allocation seed",
    )
    return p, summary, records, hashes


def add_claim(draw, ref, arm, claims, surfaces, parents):
    k, t, n = draw["input_key"], draw["candidate"], draw["normalized_candidate"]
    require(
        n and n != ref["source"] and n not in ref["teachers"] and t,
        "Input/teacher or untyped credited",
    )
    r = surfaces.setdefault((k, t), dict(key=n, claims={}))
    require(r["key"] == n, "Shared exact spelling normalized differently")
    status = "verified" if draw["discovery"] else "borderline"
    r["claims"].setdefault(arm, []).append(dict(slot=draw["ordinal"], status=status))
    if status == "borderline":
        return
    online = dict(
        scope3=draw["verification"],
        scopes4_5=draw["scopes4_5"],
        normalized_candidate=n,
        unresolved=draw.get("unresolved_normalization") or [],
    )
    require(
        decision(online, ref) == "verified"
        and draw["promoted"] is True
        and arm not in claims[k, n],
        "Unverified, unpromoted or duplicate normalized discovery",
    )
    parent = draw["parent_slot"]
    prev = []
    if parent:
        pid, info = parents[k, parent]
        require(
            pid == draw["parent_key"] and parent < draw["ordinal"],
            "Invalid prior promoted parent",
        )
        prev = info["ancestors"] + [
            dict(slot=parent, normalized_candidate=pid, stage=info["stage"])
        ]
    else:
        require(draw["parent_key"] == ref["source"], "Expected original parent")
    require(len(prev) == draw["parent_depth"], "Missing frontier ancestry")
    trace = dict(
        slot=draw["ordinal"],
        residual_slot=draw["residual_slot"],
        stage=draw["stage"],
        candidate=t,
        parent_slot=parent,
        parent_key=draw["parent_key"],
        ancestors=prev,
    )
    parents[k, draw["ordinal"]] = n, trace
    claims[k, n][arm] = trace


def check_neural(draw, seed, meta, tally, bodies):
    k, gen = draw["input_key"], draw["generation"]
    tally["neural_draws"] += 1
    q = tally["neural_draws"]
    require(
        q == draw["model_ordinal"] == gen["model_ordinal"]
        and draw["seed"] == gen["seed"] == derive(seed, "frontier-bm25-v1", k, q)
        and draw["seed"] != derive(7493, "frontier-bm25-v1", k, q),
        "Different neural seed or draw",
    )
    ids = tuple(gen["token_ids"])
    require(
        0 < len(ids) <= meta["horizon"]
        and gen["stopped"] == (ids[-1] in meta["eos_ids"])
        and (gen["stopped"] or len(ids) == meta["horizon"]),
        "Wrong generated token path or horizon",
    )
    body = ids[:-1] if gen["stopped"] else ids
    require(
        not set(meta["eos_ids"]).intersection(body)
        and body not in bodies
        and gen["sampled_source_slots"] == sorted(bodies.values())
        and gen["blocked_token_sequences"] >= len(bodies),
        "Earlier actual token body omitted, repeated or malformed",
    )
    if not gen["mask_sources"]:
        encoded = json.dumps(sorted(bodies), separators=(",", ":")).encode()
        require(
            gen["blocked_token_sequences"] == len(bodies)
            and gen["blocked_tokens_sha256"] == sha256(encoded).hexdigest(),
            "Empty-discovery mask differs from all previous token paths",
        )
    bodies[body] = draw["ordinal"]


def check_symbolic(draw, seed):
    k, slot, stage = draw["input_key"], draw["ordinal"], draw["stage"]
    require(
        stage in ("exhausted", "root", "pivot")
        and draw["model_ordinal"] is None
        and draw["seed"] == derive(seed, "frontier-distinct-v1", k, slot)
        and draw["seed"] != derive(7493, "frontier-distinct-v1", k, slot),
        "Wrong symbolic stage or seed",
    )
    if stage == "exhausted":
        require(
            draw["parent_slot"] is None and draw["eligible_before_draw"] == 0,
            "Exhausted slot has an option",
        )
    else:
        require(
            draw["eligible_before_draw"] > 0
            and (
                (stage == "root" and draw["parent_slot"] == 0)
                or (stage == "pivot" and 0 < draw["parent_slot"] < slot)
            ),
            "Wrong symbolic parent or menu size",
        )


def read_arm(
    directory, name, seed, plan, inputs, refs, warm, visited, receipts, claims, surfaces
):
    p, summary, events, hashes = protocol_checks(directory, name, seed, receipts, plan)
    arm = f"{seed}/{name}"
    allocation = read(directory / "allocation.json")
    order = sorted(inputs, key=lambda k: (derive(7493, "residual-extra-v1", k), k))
    assigned = {k: 12 + int(i < 320) for i, k in enumerate(order)}
    require(
        len(allocation) == 406
        and {r["input_key"]: r["draws"] for r in allocation} == assigned
        and all(r["id"] == inputs[r["input_key"]]["id"] for r in allocation),
        "Allocation differs from registration",
    )
    budgets = {k: Counter() for k in inputs}
    keys = {k: set(visited[k]) for k in inputs}
    bodies = defaultdict(dict)
    parents = {}
    first = {}
    all_seeds = {}
    borderline = 0
    for d in events:
        k, slot = d["input_key"], d["ordinal"]
        tally = budgets[k]
        tally["slots"] += 1
        local = tally["slots"]
        require(
            d["arm"] == name
            and d["id"] == inputs[k]["id"]
            and local == d["residual_slot"]
            and slot == warm[k] + local
            and local <= 4 * assigned[k],
            "Wrong input, checkpoint or warm ordinal",
        )
        neural = d["stage"] == "model"
        require(neural == (local in NEURAL_SLOTS), "Wrong paired/single probe cadence")
        if neural:
            check_neural(d, seed, p["model_metadata"], tally, bodies[k])
            if local == 1:
                g = d["generation"]
                first[k] = [
                    g["prompt_sha256"],
                    g["padded_width"],
                    g["bm25_example_ids"],
                    g["blocked_tokens_sha256"],
                ]
        else:
            check_symbolic(d, seed)
        all_seeds[k, local] = d["seed"]
        if d["stage"] != "exhausted":
            n = d["normalized_candidate"]
            require(
                (d["typed"] is True) == (n is not None), "Different normalization gate"
            )
            if n is not None:
                repeated = n in keys[k]
                require(
                    d["first_output"] == (not repeated) and (neural or not repeated),
                    "Invalid normalized repeat history",
                )
                keys[k].add(n)
                if neural:
                    tally["neural_typed"] += 1
                    tally["neural_typed_repeats"] += int(repeated)
        if d["discovery"] or d["possible_discovery"]:
            add_claim(d, refs[k], arm, claims, surfaces, parents)
            borderline += int(not d["discovery"])
    require(
        {k: t["neural_draws"] for k, t in budgets.items()} == assigned
        and all(t["slots"] == 4 * assigned[k] for k, t in budgets.items())
        and sum(t["neural_draws"] for t in budgets.values())
        == summary["model_draws"]
        == 5192
        and sum(t["slots"] for t in budgets.values()) == summary["slots"] == 20768
        and summary["discoveries"] == len(parents)
        and summary["inputs_hit"] == len({k for k, slot in parents})
        and summary["possible"] == borderline,
        "Incomplete arm or online result differs",
    )
    environment = dict(
        source_sha256=p["source_sha256"],
        policy_sha256=p["model_metadata"]["policy_sha256"],
        cuda_runtime=p["model_metadata"]["cuda_runtime"],
        gpu=p["model_metadata"]["gpu"],
    )
    return budgets, hashes, first, all_seeds, environment
