"""Replay all unique accepted proposals from the completed holdout at wider SAT bounds."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import threading
import tempfile
import time

from . import transfer_check


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def read_rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def encode(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False)


def select(data, holdout):
    examples = {r["id"]: r for r in read_rows(data) if r["split"] == "test"}
    pairs = {}
    draws = Counter()
    labels = set()
    total = 0
    for row in read_rows(holdout):
        total += 1
        mode, origin, prompt = row["mode"], row["origin"], row["id"]
        labels.add((mode, origin))
        if not row["verification"]["accepted"]:
            continue
        if row["verification"]["status"] != "BOUNDED_EQUIVALENT":
            raise ValueError(f"Unexpected positive verifier status in {prompt}")
        source = examples[prompt]
        if source["origin"] != origin:
            raise ValueError(f"Conflicting dataset provenance for {prompt}")
        key = (source["context"], source["source"], row["candidate"])
        if key not in pairs:
            pair_id = hashlib.sha256(encode(key).encode()).hexdigest()
            pairs[key] = {"id": pair_id, "context": key[0], "source": key[1], "candidate": key[2], "draws": []}
        pairs[key]["draws"].append(dict(prompt_id=prompt, mode=mode, origin=origin, sample=row["sample"]))
        draws[mode, origin] += 1
    return list(pairs.values()), labels, draws, total


def summary(rows, expected, draws):
    counts = defaultdict(Counter)
    inputs = defaultdict(set)
    bounds = (4, 5)
    for key in expected:
        counts[key]  # keep origin/arm combinations even when no draw passed at scope 3
    def projections(mode, origin):
        return [(mode, origin), (mode, "all"), ("all", origin), ("all", "all")]
    for (mode, origin), n in draws.items():
        for key in projections(mode, origin):
            counts[key]["accepted_draws"] += n
    for row in rows:
        seen = set()
        for draw in row["draws"]:
            for key in projections(draw["mode"], draw["origin"]):
                inputs[key].add(draw["prompt_id"])
                seen.add(key)
        statuses = {r["scope"]: r["status"] for r in row["checks"]}
        for key in seen:
            acc = counts[key]
            acc["unique_pairs"] += 1
            for scope in bounds:
                acc[f"scope_{scope}/{statuses[scope]}"] += 1
            acc["both_bounded_equivalent"] += all(statuses[s] == "BOUNDED_EQUIVALENT" for s in bounds)
            acc["counterexample_at_either"] += "COUNTEREXAMPLE" in statuses.values()
            acc["inconclusive_at_either"] += any(v in {"ERROR", "TIMEOUT"} for v in statuses.values())
    return [dict(mode=mode, origin=origin, input_ids=len(inputs[mode, origin]), **values)
            for (mode, origin), values in sorted(counts.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--holdout-dir", type=Path, help="completed holdout directory (default RUN/holdout)")
    parser.add_argument("--reuse", type=Path, help="existing completed transfer directory with matching verifier")
    parser.add_argument("--control-dir", type=Path, help="directory of independent checker controls")
    parser.add_argument("--output", type=Path, help="fresh output directory (default RUN/transfer)")
    args = parser.parse_args()
    if args.workers < 1 or args.timeout <= 0:
        parser.error("worker and timeout limits must be positive")
    run = args.run.resolve()
    held = args.holdout_dir or run / "holdout"
    holdout = held / "rollouts.jsonl"
    report = held / "report.json"
    data = run / "data" / "examples.jsonl"
    held_report = json.loads(report.read_text())
    if (held_report.get("complete") is not True or held_report["artifacts"]["rollouts.jsonl"] != sha(holdout)
            or held_report["data_sha256"] != sha(data)):
        raise ValueError("Input data or holdout ledger is incomplete or differs from its report")
    pairs, labels, draws, total_draws = select(data, holdout)
    for mode, m in held_report["metrics"].items():
        n = sum(count for (label, origin), count in draws.items() if label == mode)
        if n != m["counts"]["accepted"]:
            raise ValueError(f"Scope-3 accepted draw count differs for {mode}")
    replay_identity = {p.name: sha(p) for p in [Path(__file__).with_name("TransferCheck.java"),
                       Path(__file__).with_name("transfer_check.py"), *sorted((args.source_root / "lib").glob("*.jar"))]}
    cache = {}
    reused = 0
    reuse_evidence = {}
    if args.reuse:
        old = json.loads((args.reuse / "summary.json").read_text())
        ledger = args.reuse / "results.jsonl"
        if (not old["complete"] or old["replay_identity"] != replay_identity
            or old["artifact_sha256"]["results.jsonl"] != sha(ledger)):
            raise ValueError("Prior transfer output or checker identity mismatch")
        for item in read_rows(ledger):
            if all(r["status"] not in {"ERROR", "TIMEOUT"} for r in item["checks"]):
                cache[(item["context"], item["source"], item["candidate"])] = item["checks"]
        reuse_evidence[str(ledger)] = sha(ledger)
    out = args.output or run / "transfer"
    out.mkdir(exist_ok=False, parents=True)
    recipe = out / "recipe"
    recipe.mkdir()
    for script in ("TransferCheck.java", "transfer_check.py", "transfer_holdout.py"):
        shutil.copyfile(Path(__file__).with_name(script), recipe / script)
    controls_source = args.control_dir or run
    reuse_arg = f" --reuse '{args.reuse}'" if args.reuse else ""
    (recipe / "replay.txt").write_text(
        f"PYTHONPATH='{recipe.parent}' python -m recipe.transfer_holdout --run '{run}' "
        f"--source-root '{args.source_root.resolve()}' --workers {args.workers} --timeout {args.timeout} "
        f"--holdout-dir '{held}' --control-dir '{out/'controls'}'{reuse_arg} --output '<new-output-directory>'\n")
    controls = out / "controls"
    controls.mkdir()
    for file in [run / "verifier-controls.jsonl", controls_source / "transfer-controls.jsonl",
                 *sorted(controls_source.glob("transfer-scope-sensitive-*"))]:
        shutil.copyfile(file, controls / file.name)
    with (out / "inputs.jsonl").open("x") as stream:
        for pair in pairs:
            stream.write(encode(pair) + "\n")
    started = time.monotonic()
    completed = []
    with tempfile.TemporaryDirectory(prefix="classes-", dir=out) as classes:
        cmd = transfer_check.build(classes, args.source_root)
        local = threading.local()
        workers = []
        def replay(pair):
            key = (pair["context"], pair["source"], pair["candidate"])
            if key in cache:
                return {"id": pair["id"], "checks": cache[key], "reused": True}
            if not hasattr(local, "worker"):
                local.worker = transfer_check.Worker(cmd, args.timeout)
                workers.append(local.worker)
            return dict(local.worker.check(pair), reused=False)
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool, (out / "results.jsonl").open("x") as stream:
                for pair, result in zip(pairs, pool.map(replay, pairs)):
                    if result["id"] != pair["id"]:
                        raise ValueError("Input/replay join failed")
                    reused += result["reused"]
                    record = dict(pair, checks=result["checks"], reused=result["reused"])
                    completed.append(record)
                    stream.write(encode(record) + "\n")
                    stream.flush()
                    if len(completed) % 100 == 0:
                        print(f"Replayed {len(completed)}/{len(pairs)} unique positive pairs", flush=True)
        finally:
            for worker in workers:
                worker.close()
    rollup = dict(complete=True, seconds=time.monotonic()-started, workers=args.workers, timeout_seconds=args.timeout,
                  scope3_draws=total_draws, scope3_accepted_draws=sum(draws.values()), scope3_accepted_unique=len(pairs),
                  replay_identity=replay_identity, reused_pairs=reused, reused_artifacts=reuse_evidence,
                  scopes=[4,5], bitwidth=4, sequence_bound="same as overall scope", overflow="modular",
                  deduplication="exact strings (context, source, candidate), before deterministic native SAT",
                  claim="Each result applies to its exact masked context and concrete formulas at the recorded bounds.",
                  by_arm_origin=summary(completed, labels, draws),
                  input_sha256={str(p): sha(p) for p in [holdout, report, data]},
                  artifact_sha256={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob("*")) if p.is_file()})
    (out / "summary.json").write_text(json.dumps(rollup, indent=2) + "\n")
    print(encode(dict(unique=len(pairs), draws=sum(draws.values()), output=str(out))), flush=True)


if __name__ == "__main__":
    main()
