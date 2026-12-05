"""Compare completed, cold-start search arms on the same held-out schedule."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from .mutation_membership import proven_outside, root_support


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def digest(path):
    with path.open("rb") as stream:
        checksum = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_arm(run, arm, cohort, schedule_hash, replay_dir=None):
    generated = run / "generated" / arm
    scored = run / "scored" / arm
    protocol = load(scored / "protocol.json")
    budget = protocol["budget"]
    require(protocol["schedule_sha256"] == schedule_hash and protocol["arm"] == arm
            and protocol["inputs"] == len(cohort) and protocol["exclusion"] == "confirmed_finds_only",
            f"Scorer does not match the requested cohort or protocol for {arm}")
    summary = load(scored / "summary.json")
    gen = load(generated / "report.json")
    require(summary["complete"] and gen["complete"], f"Incomplete arm {arm}")
    artifacts = {key: digest(path) for key, path in (
        ("generated_sha256", generated / "draws.jsonl"), ("draws_sha256", scored / "draws.jsonl"),
        ("protocol_sha256", scored / "protocol.json"), ("references_sha256", scored / "references.json"),
        ("discoveries_sha256", scored / "discoveries.jsonl"),
        ("generator_report_sha256", generated / "report.json"))}
    require(all(summary[k] == value for k, value in artifacts.items()), f"Changed evidence for {arm}")
    require(gen.get("draws_sha256", gen.get("ledger_sha256")) == artifacts["generated_sha256"],
            f"Changed generator ledger for {arm}")
    if "verifier_ledger_sha256" in gen:
        require(gen["verifier_ledger_sha256"] == artifacts["draws_sha256"], "Generator used different feedback")
    refs = load(scored / "references.json")
    require(refs.keys() == cohort.keys(), f"Reference keys differ for {arm}")
    found = defaultdict(set)
    seen_typed = defaultdict(set)
    counts = Counter()
    slots = Counter()
    discoveries = []
    for raw, score in zip(rows(generated / "draws.jsonl"), rows(scored / "draws.jsonl"), strict=True):
        key, ordinal = raw["input_key"], raw["ordinal"]
        require(cohort.get(key) == raw["id"] and slots[key] + 1 == ordinal <= budget, "Invalid draw identity or ordinal")
        require(all(raw[k] == score[k] for k in ("id", "input_key", "ordinal", "seed", "candidate")),
                "Proposal and verdict disagree")
        slots[key] = ordinal
        counts["draws"] += 1
        norm = score["normalized_candidate"]
        if raw.get("prior_find_count") is not None:
            require(raw["prior_find_count"] == len(found[key]), "Generator history diverged")
        if score["typed"] is True:
            require(bool(norm), "Typed proposal lacks a normalized key")
            counts["typed"] += 1
            counts["typed_repeats"] += norm in seen_typed[key]
            seen_typed[key].add(norm)
        if score["discovery"]:
            require(score["typed"] and norm not in found[key] and norm != refs[key]["source"]
                    and norm not in refs[key]["teachers"] and score["reason"] == "discovery", "Invalid discovery")
            found[key].add(norm)
            discoveries.append((key, norm, ordinal))
        require(score["exclude_body"] == (norm in found[key]), "A failed proposal was excluded, or a find was missed")
        counts["excluded_alias_draws"] += score["exclude_body"] and not score["discovery"]
        counts["cached_unsuccessful_retries"] += score["evidence_ordinal"] is not None and not score["exclude_body"]
    require(gen["draws"] == counts["draws"] == summary["counts"].get("draws", 0), "Invalid draw totals")
    require(summary["counts"].get("typed_repeat_draws", 0) == counts["typed_repeats"], "Typed repeat mismatch")
    require(summary["distinct_verified"] == len(discoveries), "Distinct discovery mismatch")
    if (generated / "menus.jsonl").is_file():
        menus = list(rows(generated / "menus.jsonl"))
        require(digest(generated / "menus.jsonl") == gen["menus_sha256"] and
                [m["input_key"] for m in menus] == list(cohort), "Changed or incomplete mutation menus")
        for m in menus:
            require(m["draws"] == slots.get(m["input_key"], 0) and (m["draws"] == budget or m["final_available"] == 0),
                    "Unexplained missing mutation draws")
    else:
        require(counts["draws"] == len(cohort) * budget, "Missing model draws")
    by_cutoff = {}
    for k in sorted({i for i in (1, 8, 16, 32, budget) if i <= budget}):
        pairs = [(key, norm) for key, norm, ordinal in discoveries if ordinal <= k]
        hits = len({key for key, _ in pairs})
        actual = sum(min(n, k) for n in slots.values())
        observed = summary["hit_at"][str(k)]
        require((hits, len(pairs), actual) == (observed["hits"], observed["discoveries"], observed["draws"]),
                "Hit counts differ from ledger")
        by_cutoff[str(k)] = dict(hits=hits, rate=hits/len(cohort), discoveries=len(pairs), draws=actual)
    hits = by_cutoff[str(budget)]["hits"]
    pairs = {(key, norm) for key, norm, _ in discoveries}
    actual = counts["draws"]
    typed = counts["typed"]
    allocated = len(cohort) * budget
    result = dict(inputs=len(cohort), allocated=allocated, actual=actual, zero_draw_inputs=len(cohort)-len(slots),
                  typed_draws=typed, typed_repeat_draws=counts["typed_repeats"],
                  typed_repeat_rate=counts["typed_repeats"]/typed if typed else None,
                  excluded_alias_draws=counts["excluded_alias_draws"], cached_unsuccessful_retries=counts["cached_unsuccessful_retries"],
                  hit_at=by_cutoff, distinct=len(pairs), additional_after_first=len(pairs)-hits,
                  discoveries_per_input=len(pairs)/len(cohort), yield_per_attempt=len(pairs)/actual if actual else None,
                  yield_per_allocated_slot=len(pairs)/allocated, possible_additional_pairs=summary["possible_additional_pairs"],
                  artifacts=artifacts)
    if replay_dir is not None:
        replay_path = replay_dir / f"native-at32-{arm}.json"
        replay = load(replay_path)
        for field in ("arm", "schedule_sha256", "history_sha256", "data_sha256"):
            require(replay[field] == protocol[field], f"Independent replay differs on {field}")
        require(replay["complete"] and replay["generated_sha256"] == artifacts["generated_sha256"]
                and set(map(tuple, replay["confirmed_pairs"])) == set(discoveries)
                and replay["first_hit"] == summary["first_hit"]
                and replay["possible_additional_pairs"] == result["possible_additional_pairs"]
                and replay["counts"]["typed"] == typed and replay["counts"]["draws"] == actual
                and replay["counts"]["typed_repeats"] == counts["typed_repeats"],
                f"Independent native replay differs for {arm}")
        artifacts["native_replay_sha256"] = digest(replay_path)
    return result, pairs, protocol


def compare(run, arms, schedule, *, replay_dir=None, menu_index=None, design=None):
    cohort = {r["input_key"]: r["id"] for r in rows(schedule)}
    require(len(cohort) > 0 and len(cohort) == sum(1 for _ in rows(schedule)), "Duplicate or empty schedule")
    require(len(set(arms)) == len(arms) >= 2, "Need at least two distinct arms")
    schedule_hash = digest(schedule)
    results = {}
    discoveries = {}
    common = None
    mutation_menu_hash = None
    neural_settings = None
    expected = load(design) if design is not None else None
    for arm in arms:
        results[arm], discoveries[arm], protocol = audit_arm(run, arm, cohort, schedule_hash, replay_dir)
        binding = {k:v for k,v in protocol.items() if k != "arm"}
        binding["references_sha256"] = results[arm]["artifacts"]["references_sha256"]
        if common is None:
            common = binding
        require(common == binding, "Evaluation inputs, budget, seed or verifier differ among arms")
        report = load(run / "generated" / arm / "report.json")
        if arm in ("uniform32", "uniform10"):
            current = report["settings"]["menu_sha256"]
            require(mutation_menu_hash in (None, current), "Uniform arms used different mutation indexes")
            mutation_menu_hash = current
        elif arm in ("direct", "feedback"):
            current = {k:report[k] for k in ("base_revision", "base_receipt_sha256", "model_loader_sha256",
                       "temperature", "horizon", "sampler_sha256", "raw_budget", "batch_size", "runtime")}
            require(neural_settings in (None, current), "Neural arms used different sampling or model settings")
            neural_settings = current
            results[arm]["adapter_sha256"] = report["adapter_sha256"]
            if expected is not None:
                require(expected["models"][arm + "_adapter_sha256"] == report["adapter_sha256"]
                        and expected["models"]["base_revision"] == report["base_revision"],
                        f"Wrong adapter or base model for {arm}")
    if neural_settings is not None:
        common["model_generation"] = neural_settings
    if expected is not None:
        require(expected["cohort"]["sha256"] == schedule_hash and expected["seed"] == common["seed"]
                and expected["cohort"]["slots_per_input"] == common["budget"]
                and expected["start"]["history_sha256"] == common["history_sha256"], "Run design differs from ledgers")
        common["design_sha256"] = digest(design)
    if mutation_menu_hash is not None:
        common["menu_sha256"] = mutation_menu_hash
    if menu_index is not None:
        menu_hash = digest(menu_index)
        require(mutation_menu_hash in (None, menu_hash), "Mutation support differs from measured menu")
        support = {}
        for row in rows(menu_index):
            key = row["input_key"]
            require(cohort.get(key) == row["id"] and key not in support, "Invalid menu identity")
            support[key] = root_support(row)
        require(support.keys() == cohort.keys(), "Incomplete menu index")
        for arm, pairs in discoveries.items():
            results[arm]["outside_full_mutation_menu"] = sum(proven_outside(dst, support[key]) for key,dst in pairs)
        common["menu_sha256"] = menu_hash
    paired = []
    for left, right in combinations(arms, 2):
        a, b = discoveries[left], discoveries[right]
        inputs_a, inputs_b = {k for k, _ in a}, {k for k, _ in b}
        paired.append(dict(left=left, right=right, inputs_left_only=len(inputs_a-inputs_b),
                           inputs_right_only=len(inputs_b-inputs_a), inputs_both=len(inputs_a & inputs_b),
                           inputs_neither=len(cohort)-len(inputs_a | inputs_b),
                           rewrites_left_only=len(a-b), rewrites_right_only=len(b-a), rewrites_both=len(a & b)))
    return dict(complete=True, common=common, arms=results, paired=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--schedule", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", default=["direct", "feedback", "uniform32", "uniform10"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--replay-dir", type=Path, help="Cross-check the independent native replay receipts")
    parser.add_argument("--menu-index", type=Path, help="Count verified rewrites beyond the full mutation menu")
    parser.add_argument("--design", type=Path, help="Validate registered adapters, inputs and budget")
    args = parser.parse_args()
    result = compare(args.run, args.arms, args.schedule, replay_dir=args.replay_dir, menu_index=args.menu_index,
                     design=args.design)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
