#!/usr/bin/env python3
"""Evaluate the registered paired search seeds on a single GPU, keeping the archived CPU handoff."""
import argparse
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from full_menu_series import ARMS, run, seal
from replicate import ROOT, SEED, digest, read

CPU = ROOT / "evidence/v3.6/full-menu-406"
STUDY = ROOT / "evidence/v3.6/full-menu-multiseed"
REGISTRATION = STUDY / "protocol.json"
REGISTERED_SHA = "8901588feeddad9035efb05137ffccfbd0ad92dc2ea86c0b69c790405cfcadbc"


def registered_seed(seed):
    if digest(REGISTRATION) != REGISTERED_SHA or seed not in read(REGISTRATION)["independent_search_seeds"]:
        raise ValueError("Unregistered experimental protocol or search seed")
    return REGISTERED_SHA


def seeded_frontier(seed):
    """Instantiate the frozen symbolic implementation with a private module-local search seed.

    The released CPU engine reads its root seed from its module. An independent instance
    keeps its source bytes and the allocation and CPU random streams intact, including
    when several seeded policies are instantiated in one interpreter.
    """
    spec = spec_from_file_location("acgn_seeded_frontier", ROOT / "scripts/frontier_search.py")
    engine = module_from_spec(spec)
    spec.loader.exec_module(engine)
    engine.SEED = seed
    return engine.Frontier


def check_allocation(cpu, registration):
    from frontier_feedback_audit import sealed_schedule
    from full_menu_screen import continue_screen
    from residual_search import load_screen

    frozen = read(cpu / "rloo-all/protocol.json")
    screen = continue_screen(load_screen(cpu / "cpu-screen", sealed_schedule()), cpu / "full-root")
    keys = [r["input_key"] for r in screen.residual]
    archived = cpu / "rloo-all/allocation.json"
    if not (digest(archived) == registration["allocation_sha256"] == frozen["allocation_sha256"]
            and registration["allocation_seed"] == SEED
            and [(r["input_key"], r["draws"]) for r in read(archived)] == [(k, screen.budgets[k]) for k in keys]
            and Counter(screen.budgets.values()) == {12: 86, 13: 320}
            and screen.summary["draws_sha256"] == frozen["cpu_draws_sha256"] == registration["cpu_screen_draws_sha256"]
            and screen.full_root["protocol"]["full_root_native_sha256"] == registration["full_menu_native_sha256"]
            and screen.full_root["protocol"]["full_root_verified_sha256"] == registration["cpu_verified_sha256"]
            and all(frozen[k] == v for k, v in screen.full_root["protocol"].items())):
        raise ValueError("The shared CPU screen, supplemental census or allocation differs")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--evidence", type=Path, default=STUDY)
    args = cli.parse_args()
    work, evidence, base = args.work.resolve(), args.evidence.resolve(), args.base.resolve()
    registration = read(REGISTRATION)
    for seed in registration["independent_search_seeds"]:
        registered_seed(seed)
    check_allocation(CPU, registration)
    for seed, order in zip(registration["independent_search_seeds"], registration["run_order"], strict=True):
        seed_work = work / f"seed-{seed}"
        seed_output = evidence / f"seed-{seed}"
        seed_work.mkdir(parents=True, exist_ok=True)
        seed_output.mkdir(parents=True, exist_ok=True)
        for arm in order:
            model, mask = ARMS[arm]
            folder = seed_work / arm
            if not (folder / "summary.json").exists():
                run("frontier_model.py", ["--work", work / "inputs", "--base", base,
                    "--adapter", ROOT / "replication/adapters" / model / "adapter",
                    "--residual-screen", CPU / "cpu-screen", "--full-root", CPU / "full-root",
                    "--condition", "frontier", "--exclusion", mask, "--search-seed", str(seed),
                    "--output", folder], seed_work / f"{arm}.log")
            if not (folder / "prompt-audit.json").exists():
                run("residual_feedback_audit.py", ["--screen", CPU / "cpu-screen",
                    "--full-root", CPU / "full-root", "--tokenizer", base, "--arm", folder,
                    "--output", folder / "prompt-audit.json"], seed_work / f"{arm}.audit.log")
            proto = read(folder / "protocol.json")
            if not (proto["seed"] == seed and proto["registered_protocol_sha256"] == REGISTERED_SHA
                    and proto["allocation_seed"] == SEED and proto["allocation_sha256"] == registration["allocation_sha256"]):
                raise ValueError("Refusing to archive a different seed or allocation")
            seal(folder, seed_output / arm, model, mask)
            (seed_work / f"{arm}.complete").touch()
            print(f"Sealed seed {seed}, {arm}", flush=True)


if __name__ == "__main__":
    main()
