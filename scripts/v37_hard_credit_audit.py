"""Re-establish the positive training support independently of online credit receipts."""

from collections import Counter
from pathlib import Path
import time

from audit_pivot32 import decision, file_hash, outside, read, require, rows, write
from fullmenu406_verify import check_proof
from v37_audit_native import PIPELINE, check_native
from v37_hard_reward import passes_stress, tier
from v37_hard_screen import references
from v37_law_quality import certify
from v37_next_compare import HARD, check_incidents, guard_incident
from v37_next_native import PASS, seal, validate

OUT = HARD / "training-audit"


def audit():
    live = not (OUT / "SHA256SUMS").is_file()
    OUT.mkdir(exist_ok=True)
    if not live:
        validate(OUT)
    schedule = list(rows(HARD / "curriculum.jsonl.gz"))
    inputs = {r["input_key"]: r for r in schedule}
    refs = references(schedule)
    require(
        len(inputs) == len(schedule) == 706
        and all(r["status"] == "dead" for r in schedule),
        "Changed curriculum",
    )
    surfaces, quality, counts = {}, {}, {}
    initial = []
    adapters = {}
    incidents = []
    for arm in ("hard-a", "hard-b"):
        layer = HARD / "training" / arm
        validate(layer)
        report = read(layer / "report.json")
        initial.append(report["info"]["initial_adapter"])
        adapters[arm] = report["adapter_sha256"]
        events = [r for r in rows(layer / "training.jsonl.gz") if r["stage"] == "rl"]
        require(len(events) == 706, "Incomplete RLVR")
        c = Counter()
        for i, (event, row) in enumerate(zip(events, schedule, strict=True), 1):
            k = row["input_key"]
            require(
                event["input_key"] == k
                and event["step"] == i
                and len(event["scores"]) == 8,
                "Changed ordered training inputs",
            )
            awards = Counter()
            for j, (item, adv, raw) in enumerate(
                zip(
                    event["scores"],
                    event["advantages"],
                    event["raw_advantages"],
                    strict=True,
                )
            ):
                v = item["verification"]
                n = item["normalized_candidate"]
                t = item["candidate"]
                c["draws"] += 1
                resolved = v["typed"] and not item["unresolved"]
                if item["stress_required"]:
                    c["stress_tested"] += 1
                    if not passes_stress(item["stress"], True):
                        c["failed_stress"] += 1
                        require(
                            item["reward"] <= 0 and adv <= 0,
                            "Positive reward on failed cardinality",
                        )
                if any(
                    a["status"] in {"WORKER_ERROR", "TIMEOUT"} for a in item["attempts"]
                ):
                    c["retry_incidents"] += 1
                    require(
                        not item["can_reinforce"] and adv <= 0 and item["reward"] <= 0,
                        "Credited a timeout",
                    )
                if v.get("recovery"):
                    guard_incident(
                        dict(
                            verification=v,
                            promoted=False,
                            discovery=False,
                            possible_discovery=False,
                        )
                    )
                    incidents.append(
                        dict(
                            label=arm, input_key=k, slot=j, candidate=t, verification=v
                        )
                    )
                if not item["can_reinforce"]:
                    require(
                        adv == min(0.0, raw) and item["quality_reward"] == 0,
                        "Advantage leakage",
                    )
                    c["positive_rejected_before_cap"] += int(raw > 0)
                    c["positive_rejected_after_cap"] += int(adv > 0)
                    continue
                proof = dict(
                    scope3=v,
                    normalized_candidate=n,
                    scopes4_5=item["scopes4_5"],
                    unresolved=item["unresolved"],
                )
                require(
                    resolved
                    and outside(v)
                    and v["pipeline"] == PIPELINE
                    and decision(proof, refs[k]) == "verified"
                    and passes_stress(item["stress"], "#" in t or "#" in row["source"])
                    and adv == raw,
                    "False positive support",
                )
                c["positive_advantages"] += int(adv > 0)
                awards[n] += item["quality_reward"]
                rec = surfaces.setdefault((k, t), dict(key=n, claims={}))
                require(rec["key"] == n, "Conflicting normalization")
                rec["claims"].setdefault(arm, []).append(
                    dict(slot=j, status="verified")
                )
                quality.setdefault((k, t), set()).add(tier(item["quality"]))
            require(
                all(0 < v <= 3.0000001 for v in awards.values()),
                "More than one award per key",
            )
            c["credited_keys"] += len(awards)
            c["groups_with_credit"] += int(bool(awards))
            c["nontrivial_keys"] += sum(a > 1 for a in awards.values())
        require(c["credited_keys"] == report["credited_keys"], "Missing credited key")
        counts[arm] = dict(c)
    require(
        initial[0] == initial[1] and len(set(adapters.values())) == 2,
        "Initialization or adapter mismatch",
    )
    if live:
        write(
            OUT / "design.json",
            dict(
                training_design=file_hash(HARD / "design.json"),
                source=file_hash(Path(__file__)),
                adapters=adapters,
                scope="Fresh replay of every training surface that earned positive law credit. Check all rejection floors, identities, callback verdicts and counters.",
            ),
        )
        start = time.monotonic()
        check_native(OUT, inputs, refs, surfaces)
        write(
            OUT / "timing.json",
            dict(native_wall_s=time.monotonic() - start, cuda_stream_s=0),
        )
    check_incidents(OUT, inputs, incidents, live)
    checked, _ = check_proof(OUT, inputs, refs, surfaces)
    require(
        all(v["outcome"] in PASS for v in checked.values()), "Training surface refuted"
    )
    for r in rows(OUT / "stress.jsonl.gz"):
        k = r["input_key"]
        v = certify(inputs[k]["context"], r["source_tree"], r["candidate_tree"])
        require(quality[k, r["candidate"]] == {tier(v)}, "Law tier did not replay")
    if live:
        write(OUT / "summary.json", counts)
        seal(OUT)
    require(read(OUT / "summary.json") == counts, "Recount changed")
    print(counts)


if __name__ == "__main__":
    audit()
