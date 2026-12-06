#!/usr/bin/env python3
"""Run the 8 root / 8 model / 16 mutation experiment with the frozen verifier."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from replay_retrieval import materialize, retrieve
from replicate import ROOT, RELEASE, CLASSES, SEMANTIC, NORMALIZER, RECEIPT, digest, jsonl, prepare

RUNTIME = ROOT / "rl/equality_explorer/normalizer_runtime.py"
NATIVE = ["--classes", CLASSES, "--normalizer", NORMALIZER, "--release", RELEASE,
          "--normalizer-runtime", RUNTIME, "--semantic-classes", SEMANTIC]


def run(module, *arguments):
    subprocess.run([sys.executable, "-m", "rl.equality_explorer." + module, *arguments], cwd=ROOT, check=True)


def freeze(path, contents):
    if path.exists() and path.read_bytes() != contents:
        raise ValueError(f"Configuration at {path} changed. Choose a separate --output directory.")
    if not path.exists():
        path.write_bytes(contents)


def shared_widths(base, schedule, selections, destination):
    from transformers import AutoTokenizer
    from rl.equality_explorer.hybrid_neural import make_prompt
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    queries = list(jsonl(schedule))
    lengths = [0] * len(queries)
    for path in selections:
        for i, (row, ret) in enumerate(zip(queries, jsonl(path), strict=True)):
            ids, _ = make_prompt(tokenizer, row, ret, 2048, 96)
            lengths[i] = max(lengths[i], len(ids))
    widths = [max(lengths[i:i+16]) for i in range(0, len(lengths), 16)]
    freeze(destination, json.dumps(dict(keys=[r["input_key"] for r in queries], widths=widths)).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["uniform", "recorded", "bank", "recorded-bank", "pilot", "labels", "compare"])
    parser.add_argument("--work", required=True, type=Path, help="prepared four-arm workspace")
    parser.add_argument("--output", required=True, type=Path, help="separate directory for this hybrid run")
    parser.add_argument("--base", type=Path, help="verified local base snapshot (default WORK/base)")
    parser.add_argument("--historical-rankers", action="store_true",
                        help="reproduce the original intrinsic and transfer-yield ranking comparison")
    parser.add_argument("--inputs", type=int, default=649, help="held-out schedule prefix, 1 to 649")
    args = parser.parse_args()
    if not 1 <= args.inputs <= 649:
        parser.error("choose 1 to 649 held-out inputs")
    if args.stage == "labels" and not args.historical_rankers:
        parser.error("labels belongs to the historical comparison; use --historical-rankers for that reproduction")
    work, out = args.work.resolve(), args.output.resolve()
    prepare(work)
    out.mkdir(parents=True, exist_ok=True)
    base = args.base.resolve() if args.base else work / "base"
    parent = work / "training/direct/adapter"
    data = work / "cohort/dataset/examples.jsonl"
    schedule = out / "schedule.jsonl"
    raw = (work / "schedules/heldout.jsonl").read_bytes().splitlines(keepends=True)
    freeze(schedule, b"".join(raw[:args.inputs]))
    protocol = dict(inputs=args.inputs, schedule_sha256=digest(schedule), data_sha256=digest(data),
                    release="444c4079f8b67f2d4940ed660662fef755d70487",
                    verifier_receipt=digest(ROOT / "build/verifier/build.json"), mutation_seed=7493,
                    model_seed=12839, slots=[8, 8, 16])
    freeze(out/"protocol.json", (json.dumps(protocol, indent=2)+"\n").encode())
    menu = out / "menus.jsonl"
    history = out / "empty-history.jsonl"
    uniform = out / "uniform/scored/uniform32/draws.jsonl"
    staged = out / "training-inputs"
    pilot_queries = staged / "train-schedule.jsonl"
    bank = out / "bank.jsonl"
    expanded = out / "bank-expanded.jsonl"
    embargo = bank.with_suffix(".embargo.jsonl")
    pilot_refs = out / "pilot-refs/training-references.json"
    pilot = out / "pilot"
    model = ["--base", base, "--base-receipt", RECEIPT, "--adapter", parent]
    native = ["--classes",CLASSES,"--release",RELEASE,"--normalizer-runtime",RUNTIME,
              "--semantic-classes",SEMANTIC]

    if args.stage in {"recorded", "compare"}:
        menu_receipt = json.loads(menu.with_suffix(".build.json").read_bytes())
        required = {"complete": True, "menu_sha256": digest(menu),
                    "schedule_sha256": digest(schedule), "normalizer_sha256": digest(NORMALIZER/"build.json"),
                    "builder_sha256": digest(ROOT/"rl/equality_explorer/prepare_mutation_menus.py")}
        if (any(menu_receipt.get(k) != v for k, v in required.items())
                or any("unresolved_menu" not in row for row in jsonl(menu))):
            raise ValueError("Original mutation menus do not match this run's inputs and normalizer")

    def score(middle, folder):
        run("hybrid_mutation", *NATIVE, "--output", folder, "--schedule", schedule,
            "--root-index", menu, "--uniform-draws", uniform, "--model-draws", middle,
            "--data", data, "--inputs", str(args.inputs))
        run("compare_hybrid", "--folder", folder, "--schedule", schedule,
            "--menu-index", menu, "--uniform-scored", uniform)

    if args.stage == "uniform":
        run("prepare_mutation_menus", "--schedule", schedule, "--classes", CLASSES, "--normalizer",
            NORMALIZER, "--normalizer-runtime", RUNTIME, "--release", RELEASE, "--output", menu)
        run("exclusion_history", "--schedule", schedule, "--output", history)
        run("run_exclusion", *NATIVE, "--run", out/"uniform", "--schedule", schedule,
            "--history", history, "--data", data, "--arm", "uniform32", "--menu-index", menu)
    elif args.stage == "recorded":
        materialize(staged, ["bm25-middle.jsonl"])
        score(staged/"bm25-middle.jsonl", out/"recorded")
    elif args.stage in {"bank", "recorded-bank"}:
        training = parent.parent
        if args.stage == "recorded-bank":
            from training_ledger import load
            training = staged / "historical-direct706"
            load("direct706", training)
        materialize(staged, ["train-schedule.jsonl"])
        run("build_rewrite_bank", *native, "--normalizer", NORMALIZER, "--cohort", work/"cohort",
            "--training", training, "--pilot-train", pilot_queries, "--output", bank)
    elif args.stage == "pilot":
        retrieval = out / "pilot-retrieval.jsonl"
        retrieve("bm25", bank, pilot_queries, retrieval, out)
        run("hybrid_neural", "prepare", *NATIVE, "--schedule", pilot_queries,
            "--data", data, "--output", pilot_refs.parent)
        run("hybrid_neural", "train", *NATIVE, *model, "--schedule", pilot_queries,
            "--references", pilot_refs, "--retrieval", retrieval, "--output", pilot)
        run("expand_rewrite_bank", *NATIVE, "--initial", bank, "--embargo", embargo, "--data", data,
            "--pilot-draws", pilot/"draws.jsonl", "--pilot-report", pilot/"report.json", "--output", expanded)
    elif args.stage == "labels":
        run("measure_pivot_yields", "--bank", expanded, "--bank-report", expanded.with_suffix(".report.json"),
            "--data", data, "--embargo", embargo, "--classes", CLASSES, "--runtime", RUNTIME,
            "--normalizer", NORMALIZER, "--semantic", SEMANTIC, "--release", RELEASE, "--output", out/"intrinsic")
        run("run_transfer_measurement", "all", "--recipe-dir", ROOT/"replication/transfer",
            "--output", out/"transfer", "--data", data, "--bank", expanded, "--embargo", embargo, *model, *NATIVE)
    elif args.stage == "compare":
        arms = {"bm25": out}
        if args.historical_rankers:
            arms.update(intrinsic=out/"intrinsic", transfer=out/"transfer/training")
        selections = {}
        for arm, labels in arms.items():
            selections[arm] = out/(arm+"-selections.jsonl")
            retrieve(arm, expanded, schedule, selections[arm], labels)
        widths = out/"paired-widths.json"
        shared_widths(base, schedule, selections.values(), widths)
        menu_rows = list(jsonl(menu))
        empty = {r["input_key"] for r in menu_rows if not r["uniform32"]}
        empty_schedule = out/"empty-menu-schedule.jsonl"

        def filter_empty(src, dest):
            lines = (line for line in src.read_bytes().splitlines(keepends=True)
                     if json.loads(line)["input_key"] in empty)
            freeze(dest, b"".join(lines))

        if empty:
            filter_empty(schedule, empty_schedule)
            empty_retrievals = [out/(arm+"-empty-selections.jsonl") for arm in arms]
            for src, dest in zip(selections.values(), empty_retrievals, strict=True):
                filter_empty(src, dest)
            shared_widths(base, empty_schedule, empty_retrievals, out/"empty-widths.json")
        from rl.equality_explorer.compare_hybrid import grouped, arm_metrics
        from rl.equality_explorer.mutation_membership import root_support
        ids = {r["input_key"]:r["id"] for r in jsonl(schedule)}
        support = {r["input_key"]:root_support(r) for r in menu_rows}
        matched = {}
        for arm, retrieval in selections.items():
            middle = out/(arm+"-middle")
            run("hybrid_neural", "evaluate", *NATIVE, *model, "--schedule", schedule,
                "--references", uniform.parent/"references.json", "--stage1", uniform,
                "--menus", menu, "--retrieval", retrieval, "--batch-widths", widths, "--output", middle)
            search = out/(arm+"-search")
            score(middle/"draws.jsonl", search)
            ledgers = grouped(search/"hybrid/draws.jsonl", ids)
            if empty:
                fallback = out/(arm+"-empty")
                run("hybrid_neural", "evaluate", *NATIVE, *model, "--schedule", empty_schedule,
                    "--references", uniform.parent/"references.json", "--stage1", uniform,
                    "--menus", menu, "--retrieval", out/(arm+"-empty-selections.jsonl"),
                    "--batch-widths", out/"empty-widths.json", "--empty-root-only", "--samples", "32",
                    "--output", fallback)
                ledgers.update(grouped(fallback/"verdicts.jsonl", {k:ids[k] for k in empty}))
            if any(len(draws) != 32 for draws in ledgers.values()):
                raise ValueError("Actual-draw comparison requires 32 proposals for every input")
            matched[arm] = arm_metrics(ledgers, support)[0]
        freeze(out/"retriever-comparison.json", (json.dumps(matched, indent=2)+"\n").encode())


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
