"""Run one search generator alongside its native verifier and propagate worker failures."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def stop_group(process):
    # Workers may own native Java subprocesses. Closing the whole child group
    # also releases the journal lock if the peer fails or the caller interrupts.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def supervise(workers, logs):
    logs.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        def interrupt(signum, _frame):
            raise SystemExit(128 + signum)

        for sig in (signal.SIGTERM, signal.SIGHUP):
            previous = signal.signal(sig, interrupt)
            stack.callback(signal.signal, sig, previous)
        processes = {}
        for label, cmd in workers.items():
            stream = stack.enter_context((logs / (label + ".log")).open("a"))
            process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            processes[label] = process
            stack.callback(stop_group, process)
        while True:
            states = {label: process.poll() for label, process in processes.items()}
            for label, code in states.items():
                if code not in (0, None):
                    raise RuntimeError(f"{label} exited with status {code}. See {logs / (label + '.log')}")
            if all(code == 0 for code in states.values()):
                return
            time.sleep(.25)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "schedule", "history", "data", "classes", "normalizer", "release"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("normalizer-runtime", "semantic-classes", "menu-index", "base", "base-receipt", "adapter"):
        cli.add_argument("--" + name, type=Path)
    cli.add_argument("--arm", required=True, choices=("direct", "feedback", "uniform32", "uniform10"))
    cli.add_argument("--budget", type=int, default=32)
    cli.add_argument("--seed", type=int, default=7493)
    cli.add_argument("--batch-size", type=int, default=32)
    args = cli.parse_args()
    with args.schedule.open() as source:
        inputs = sum(1 for _ in source)
    if not inputs:
        cli.error("The schedule must include at least one predicate")
    package = "rl.equality_explorer."
    ack = args.run / "scored" / args.arm / "draws.jsonl"
    output = args.run / "generated" / args.arm
    common = ["--schedule", args.schedule, "--history", args.history, "--seed", str(args.seed)]
    score = [sys.executable, "-m", package + "score_exclusion", *common, "--budget", str(args.budget),
             "--inputs", str(inputs), "--arm", args.arm, "--run", args.run, "--data", args.data,
             "--release", args.release, "--classes", args.classes, "--normalizer", args.normalizer, "--follow"]
    if args.normalizer_runtime:
        score.extend(("--normalizer-runtime", args.normalizer_runtime))
    if args.semantic_classes:
        score.extend(("--semantic-classes", args.semantic_classes))
    if args.arm.startswith("uniform"):
        if not args.menu_index:
            cli.error("Uniform search requires --menu-index")
        generate = [sys.executable, "-m", package + "exclusion_mutation", *common, "--output", output,
                    "--budget", str(args.budget), "--arm", args.arm, "--ack", ack, "--menu-index", args.menu_index]
    else:
        if not (args.base and args.base_receipt and args.adapter):
            cli.error("Neural search requires --base, --base-receipt and --adapter")
        generate = [sys.executable, "-m", package + "exclusion_decode", *common, "--output", output,
                    "--draw-budget", str(args.budget), "--feedback", ack, "--batch-size", str(args.batch_size),
                    "--base", args.base, "--base-receipt", args.base_receipt, "--adapter", args.adapter]
    supervise({"score-" + args.arm: score, "generate-" + args.arm: generate}, args.run / "logs")


if __name__ == "__main__":
    main()
