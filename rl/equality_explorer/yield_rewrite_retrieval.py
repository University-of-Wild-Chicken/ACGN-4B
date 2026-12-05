"""Retrieve verified training rewrite examples using their measured mutation yield."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from .rewrite_retrieval import PUBLIC, RewriteIndex, read_rows, write_rows


MIN_SCORE_RATIO = 0.70
PIVOT_ALLOCATION = 16


class MeasuredYieldIndex(RewriteIndex):
    """Common retrieval policy for measured per-example utility."""

    def __init__(self, entries, measurements):
        super().__init__(entries)
        bank = {entry["example_id"]: entry for variants in self.examples.values() for entry in variants.values()}
        self.yields = {}
        for measurement in measurements:
            example_id = measurement["example_id"]
            entry = bank.get(example_id)
            if entry is None or example_id in self.yields:
                raise ValueError("Unknown or duplicate pivot measurement")
            if (measurement["input_key"] != entry["input_key"] or
                    measurement["pivot_normalized_key"] != entry["normalized_candidate"]):
                raise ValueError("Pivot measurement identity mismatch")
            self.yields[example_id] = self.measured_yield(entry, measurement)
        if self.yields.keys() != bank.keys():
            raise ValueError("Pivot measurements must cover every bank example")

    def measured_yield(self, entry, measurement):
        raise NotImplementedError

    def search_with_trace(self, query):
        ranked = self.ranked_sources(query)
        selected = self.select_sources(ranked)
        trace = {"decision": "fewer_than_two_examples", "eligible_examples": 0}
        if len(selected) < 2:
            return selected, trace
        anchor, reference = selected
        anchor_shape = self.source_shapes[anchor["input_key"]]
        reference_yield = self.yields[reference["example_id"]]
        best = None
        best_key = None
        eligible = 0
        for source_key, score in ranked:
            if score < MIN_SCORE_RATIO * reference["retrieval_score"]:
                break
            if self.source_shapes[source_key] == anchor_shape:
                continue
            for entry in self.examples[source_key].values():
                if entry["group"] == anchor["group"]:
                    continue
                training_yield = self.yields[entry["example_id"]]
                eligible += 1
                if training_yield <= reference_yield:
                    continue
                key = (-training_yield, -score, len(entry["candidate"]), entry["example_id"])
                if best_key is None or key < best_key:
                    best_key = key
                    best = {**{field: entry[field] for field in PUBLIC}, "retrieval_score": score}
        chosen = best or reference
        trace.update(decision="higher_training_yield" if best else "retain_reference",
                     eligible_examples=eligible, reference_id=reference["example_id"],
                     selected_id=chosen["example_id"], reference_yield=reference_yield,
                     selected_yield=self.yields[chosen["example_id"]],
                     reference_score=reference["retrieval_score"], selected_score=chosen["retrieval_score"])
        return [anchor, chosen], trace

    def search(self, row, limit=2):
        if limit != 2:
            raise ValueError("This policy allocates exactly two retrieval slots")
        return self.search_with_trace(row)[0]


class YieldRewriteIndex(MeasuredYieldIndex):
    def measured_yield(self, entry, measurement):
        count = measurement["distinct_verified"]
        draws = measurement["draws"]
        children = measurement["verified_children"]
        if (measurement["allocation"] != PIVOT_ALLOCATION or type(count) is not int or
                type(draws) is not int or not 0 <= count <= draws <= PIVOT_ALLOCATION or
                not isinstance(children, list) or len(set(children)) != len(children) or len(children) != count):
            raise ValueError("Inconsistent pivot measurement or draw budget")
        known = self.examples[entry["input_key"]].keys()
        if (set(children).intersection(known) or entry["normalized_source"] in children
                or set(children).intersection(entry["teacher_keys"])):
            raise ValueError("A measured child was already known for this source")
        return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("index", "yields", "yield-report", "schedule", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    report = json.loads(args.yield_report.read_text())
    if (report.get("complete") is not True or report.get("bank_sha256") != sha256(args.index.read_bytes()).hexdigest()
            or report.get("sha256") != sha256(args.yields.read_bytes()).hexdigest()
            or report.get("allocation_per_pivot") != PIVOT_ALLOCATION):
        raise ValueError("Incomplete or mismatched measurement receipt")
    index = YieldRewriteIndex(read_rows(args.index), read_rows(args.yields))
    if report.get("examples") != len(index.yields):
        raise ValueError("Measurement coverage does not match receipt")
    write_selections(index, args.schedule, args.output, args.trace)


def write_selections(index, schedule, output, trace_output=None):
    results = []
    traces = []
    for row in read_rows(schedule):
        examples, trace = index.search_with_trace(row)
        identity = {"id": row["id"], "input_key": row["input_key"]}
        results.append({**identity, "examples": examples})
        traces.append({**identity, **trace})
    write_rows(output, results)
    if trace_output:
        write_rows(trace_output, traces)


if __name__ == "__main__":
    main()
