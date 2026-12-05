"""Draw uniformly from source-only mutations, removing only confirmed discoveries."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

from .policy import Prompt, menu_options
from .proposals import proposal_candidates
from .train import stable_seed


def mutation_menu(context, source, *, proposal_limit=None, positions=512, replacement_tokens=32):
    """Return the eligible one-site mutation strings in deterministic order."""
    if positions < 1 or replacement_tokens < 0:
        raise ValueError("Invalid position or replacement token limit")
    # proposal_candidates interleaves edit sites before applying its list slice.
    # The largest Python slice includes every proposed edit in the uncapped arm.
    candidates = proposal_candidates(source, limit=sys.maxsize if proposal_limit is None else proposal_limit)
    prompt = Prompt.read(context, source)
    capacity = SimpleNamespace(config=SimpleNamespace(positions=positions))
    options, edits = menu_options(capacity, prompt, candidates)
    return [option for option, edit in zip(options, edits, strict=True)
            if len(edit.replacement) - 1 <= replacement_tokens]


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class SearchPool:
    """One input's ordered menu, normalized classes of verified finds, and RNG."""
    def __init__(self, options, normalized, seed, *, found=()):
        self.keys = normalized
        if len(set(options)) != len(options) or any(text not in normalized for text in options):
            raise ValueError("Repeated or unkeyed mutation options")
        self.found = set(found)
        self.available = [s for s in options if self.keys[s] not in self.found]
        self.rng = random.Random(seed)

    def propose(self):
        return self.rng.choice(self.available)

    def acknowledge(self, candidate, result):
        if candidate not in self.available or result["candidate"] != candidate:
            raise ValueError("ACK for a different or already excluded mutation")
        dst = self.keys[candidate]
        if dst != result["normalized_candidate"]:
            raise ValueError("Mutation and oracle normalized keys disagree")
        if result["discovery"]:
            if not dst or dst in self.found or not result["typed"]:
                raise ValueError("Inconsistent discovery ACK")
            self.found.add(dst)
            self.available = [s for s in self.available if self.keys[s] != dst]
        elif result.get("exclude_body"):
            raise ValueError("An already excluded class entered the finite mutation pool")


def wait_ack(stream, path, failed_path):
    """Follow the flushed score ledger, withholding the next round until ACK."""
    while True:
        if stream is not None:
            position = stream.tell()
            line = stream.readline()
            if line.endswith(b"\n"):
                return stream, json.loads(line)
            stream.seek(position)
        elif path.is_file():
            stream = path.open("rb")
            continue
        if failed_path.exists():
            raise RuntimeError(f"Native scorer stopped at {failed_path}")
        time.sleep(.08)


def generate(schedule, history, menu_index, destination, ack_path, *, arm, proposal_limit,
             budget=32, seed=7493):
    """Serialize writers so a second generator cannot truncate a live ledger."""
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "generator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _generate(schedule, history, menu_index, destination, ack_path, arm=arm,
                         proposal_limit=proposal_limit, budget=budget, seed=seed)


def _generate(schedule, history, menu_index, destination, ack_path, *, arm, proposal_limit, budget, seed):
    """Replay any completed prefix, then draw one round at a time with native feedback."""
    if budget < 1:
        raise ValueError("Expected a positive budget")
    settings = dict(arm=arm, budget=budget, seed=seed, proposal_limit=proposal_limit,
                    sample="uniform_with_replacement_until_verified_normalized_class_exclusion",
                    positions=512, replacement_tokens=32, schedule_sha256=digest(schedule),
                    history_sha256=digest(history), menu_sha256=digest(menu_index))
    binding = destination / "protocol.json"
    if binding.exists() and json.loads(binding.read_bytes()) != settings:
        raise ValueError("Uniform sampler protocol changed")
    write_json(binding, settings)
    draw_path = destination / "draws.jsonl"
    menu_path = destination / "menus.jsonl"
    report_path = destination / "report.json"
    if report_path.exists():
        report = json.loads(report_path.read_bytes())
        if (not report["complete"] or report["settings"] != settings
                or digest(draw_path) != report["draws_sha256"]
                or digest(menu_path) != report["menus_sha256"]):
            raise ValueError("Conflicting completed uniform run")
        return report
    states = []
    seen = set()
    for record, prior, menu in zip(read_rows(schedule), read_rows(history), read_rows(menu_index), strict=True):
        key = record["input_key"]
        if key in seen or any((x["id"], x["input_key"]) != (record["id"], key) for x in (prior, menu)):
            raise ValueError("Inconsistent schedule, menu or history identity")
        seen.add(key)
        if prior.get("candidates") or prior.get("outputs"):
            raise ValueError("Supply carried-in confirmed discoveries as normalized_keys")
        sample_seed = stable_seed(seed, "exclusion-mutation", key)
        pool = SearchPool(menu[arm], menu["keys"], sample_seed, found=prior["normalized_keys"])
        states.append((dict(input_key=key, id=record["id"], seed=sample_seed), pool,
                       len(menu[arm]), len(pool.available)))
    if not states:
        raise ValueError("Empty schedule")
    # A torn append is never a committed draw. Preserve every earlier complete line.
    if draw_path.exists():
        with draw_path.open("rb+") as stream:
            while True:
                pos = stream.tell()
                line = stream.readline()
                if not line or not line.endswith(b"\n"):
                    stream.truncate(pos)
                    break
    existing = read_rows(draw_path) if draw_path.exists() else []
    total = 0
    per_input = Counter()
    ack = None
    try:
        with draw_path.open("a") as ledger:
            for ordinal in range(1, budget + 1):
                pending = []
                for ident, pool, _, _ in states:
                    if not pool.available:
                        continue
                    record = dict(**ident, ordinal=ordinal, candidate=pool.propose(),
                                  remaining_menu=len(pool.available))
                    if total < len(existing):
                        if existing[total] != record:
                            raise ValueError("Stored proposal disagrees with seeded causal replay")
                    else:
                        ledger.write(json.dumps(record, allow_nan=False) + "\n")
                    pending.append((pool, record))
                    total += 1
                    per_input[ident["input_key"]] += 1
                ledger.flush()
                for pool, record in pending:
                    ack, result = wait_ack(ack, ack_path, ack_path.with_name("failed-draw.json"))
                    if any(result[k] != record[k] for k in ("id", "input_key", "seed", "ordinal", "candidate")):
                        raise ValueError("ACK does not match its pending draw")
                    pool.acknowledge(record["candidate"], result)
    finally:
        if ack is not None:
            ack.close()
    if total < len(existing):
        raise ValueError("Unexpected trailing draws")
    counts = Counter(inputs=len(states), draws=total)
    histogram = Counter()
    with menu_path.with_suffix(".tmp").open("w") as out:
        for ident, pool, size, initial in states:
            spent = per_input[ident["input_key"]]
            final = len(pool.available)
            row = dict(**ident, eligible=size, excluded_from_history=size-initial,
                       available=initial, final_available=final, draws=spent, exhausted=not final)
            out.write(json.dumps(row) + "\n")
            counts.update(eligible=size, available=initial, excluded_from_history=size-initial,
                          final_available=final, exhausted=int(not final), exhausted_before_budget=int(spent<budget),
                          budget_filled=int(spent==budget), zero_draw_inputs=int(spent==0))
            histogram[initial] += 1
    menu_path.with_suffix(".tmp").replace(menu_path)
    report = dict(complete=True, arm=arm, **counts, draw_budget=budget,
                  available_menu_size_histogram=dict(sorted(histogram.items())),
                  settings=settings, draws_sha256=digest(draw_path), menus_sha256=digest(menu_path))
    write_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("schedule", "history", "menu-index", "output", "ack"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--arm", choices=["uniform32", "uniform10"], required=True)
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7493)
    args = parser.parse_args()
    report = generate(args.schedule, args.history, args.menu_index, args.output, args.ack, arm=args.arm,
                      proposal_limit=10 if args.arm=="uniform10" else None, budget=args.budget, seed=args.seed)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
