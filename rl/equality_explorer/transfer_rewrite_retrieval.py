"""Rank examples by verified descendants of model-generated pivots on other training predicates."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from .rewrite_retrieval import read_rows, write_rows
from .yield_rewrite_retrieval import MeasuredYieldIndex, write_selections


TRIALS_PER_EXAMPLE = 4
MODEL_DRAWS = 8
MUTATION_DRAWS = 16
NORMALIZED_KEY = re.compile(r"[0-9a-f]{64}")


class TransferYieldIndex(MeasuredYieldIndex):
    def measured_yield(self, entry, measurement):
        trials = measurement["trials"]
        if len(trials) != TRIALS_PER_EXAMPLE:
            raise ValueError("Transfer measurements require four distinct training targets")
        targets = set()
        total = 0
        for trial in trials:
            target = trial["input_key"]
            if (not isinstance(target, str) or not NORMALIZED_KEY.fullmatch(target)
                    or target == entry["input_key"] or target in targets):
                raise ValueError("Transfer trial target is missing, repeated or the example itself")
            targets.add(target)
            usable = trial["usable_pivots"]
            count = trial["distinct_verified"]
            children = trial["verified_children"]
            if (type(usable) is not int or not 0 <= usable <= MODEL_DRAWS
                    or type(count) is not int or not 0 <= count <= MUTATION_DRAWS
                    or not isinstance(children, list) or len(children) != count
                    or any(not isinstance(child, str) or not NORMALIZED_KEY.fullmatch(child) for child in children)
                    or len(set(children)) != count or (count and not usable)):
                raise ValueError("Inconsistent verified descendant count or usable pivot count")
            total += count
        if type(measurement["distinct_verified"]) is not int or total != measurement["distinct_verified"]:
            raise ValueError("Transfer utility must sum all four target trials, including zeros")
        return total


def ranked_examples(entries, measurements):
    """Return the inspected ranking with tied ranks and all four trials in each denominator."""
    bank = {entry["example_id"]: entry for entry in entries}
    last_score = None
    for position, row in enumerate(sorted(measurements, key=lambda r: (-r["distinct_verified"], r["example_id"])), 1):
        score = row["distinct_verified"]
        if score != last_score:
            rank = position
            last_score = score
        entry = bank[row["example_id"]]
        trials = row["trials"]
        yield dict(rank=rank, example_id=entry["example_id"], input_key=entry["input_key"],
                   group=entry["group"], context=entry["context"], source=entry["source"], candidate=entry["candidate"],
                   trial_count=len(trials), trials_with_usable_pivot=sum(t["usable_pivots"] > 0 for t in trials),
                   trials_with_descendants=sum(t["distinct_verified"] > 0 for t in trials),
                   distinct_verified_descendants=score,
                   trials=[{key: t[key] for key in ("input_key", "usable_pivots", "distinct_verified")} for t in trials])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "yields", "yield-report", "schedule", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--ranking", type=Path)
    args = parser.parse_args()
    report = json.loads(args.yield_report.read_text())
    if (report.get("complete") is not True or report.get("bank_sha256") != sha256(args.index.read_bytes()).hexdigest()
            or report.get("sha256") != sha256(args.yields.read_bytes()).hexdigest()
            or report.get("trials_per_example") != TRIALS_PER_EXAMPLE):
        raise ValueError("Incomplete or mismatched transfer measurement receipt")
    entries, measurements = list(read_rows(args.index)), list(read_rows(args.yields))
    index = TransferYieldIndex(entries, measurements)
    if report.get("examples") != len(index.yields):
        raise ValueError("Transfer measurement coverage does not match receipt")
    write_selections(index, args.schedule, args.output, args.trace)
    if args.ranking:
        write_rows(args.ranking, ranked_examples(entries, measurements))


if __name__ == "__main__":
    main()
