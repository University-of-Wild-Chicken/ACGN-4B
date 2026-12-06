#!/usr/bin/env python3
"""Recount exact token-body repeats in the published search, split by the CPU screen."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path

from audit_pivot32 import INPUTS, ROOT, file_hash, indexed, payload_hash, read, require, rows

FRONTIER = ROOT / "evidence/v3.6/frontier"


def load_draws(folder):
    report = read(folder / "summary.json")
    path = folder / "draws.jsonl.gz"
    require(
        report["complete"]
        and file_hash(path) == report["draws_sha256"]
        and file_hash(folder / "protocol.json") == report["protocol_sha256"],
        "Incomplete or changed arm",
    )
    return report, rows(path)


@dataclass
class RepeatHistory:
    """Token bodies are per model/input; the normalized-key history includes mutation attempts."""

    bodies: set = field(default_factory=set)
    neural_texts: set = field(default_factory=set)
    evaluated_keys: set = field(default_factory=set)

    def observe(self, draw):
        if draw["stage"] == "exhausted":
            return Counter()
        norm = draw["normalized_candidate"]
        typed = draw["typed"] is True
        require(typed == (norm is not None), "A typed candidate is missing a normalized key")
        repeated_key = typed and norm in self.evaluated_keys
        if typed:
            require(
                repeated_key == (not draw["first_output"]),
                "Normalized repeat status disagrees with history",
            )
            self.evaluated_keys.add(norm)
        if draw["stage"] != "model":
            require(not repeated_key, "Repeated mutation key in a without-replacement arm")
            return Counter()
        gen = draw["generation"]
        tokens = tuple(gen["token_ids"])
        require(
            len(tokens) > 0 and (gen["stopped"] or len(tokens) == 96), "Incomplete decoded sequence"
        )
        body = tokens[:-1] if gen["stopped"] else tokens
        repeated_body = body in self.bodies
        surface = draw["candidate"].strip()
        repeated_surface = surface in self.neural_texts
        require(not repeated_body or repeated_surface, "Same token body decoded as different text")
        require(
            not (typed and repeated_body) or repeated_key, "Repeated typed body has a fresh key"
        )
        self.bodies.add(body)
        self.neural_texts.add(surface)
        return Counter(
            model_draws=1,
            model_typed=typed,
            exact_neural_body_repeats=repeated_body,
            repeated_neural_text=repeated_surface,
            same_text_new_tokenization=repeated_surface and not repeated_body,
            exact_typed_repeats=typed and repeated_body,
            exact_untyped_repeats=not typed and repeated_body,
            typed_normalized_repeats=repeated_key,
            typed_repeat_new_body=repeated_key and not repeated_body,
            model_discoveries=draw["discovery"],
            model_horizon_completions=not gen["stopped"],
        )


def baseline():
    inputs = indexed(rows(INPUTS / "schedules/heldout.jsonl"), "input_key")
    input_digest = payload_hash(INPUTS / "schedules/heldout.jsonl")
    require(
        input_digest == read(ROOT / "replication/inputs.json")["schedules/heldout.jsonl"]["sha256"],
        "Changed held-out schedule",
    )
    source, symbolic = load_draws(FRONTIER / "exclusive/symbolic-multi")
    cpu_hits = {d["input_key"] for d in symbolic if d["discovery"]}
    require(len(cpu_hits) == 208 and len(inputs) == 649, "Unexpected screen cohort")
    result = {}
    for arm in ("bm25-open", "bm25-frontier", "bm25-frontier-rloo"):
        summary, ledger = load_draws(FRONTIER / arm)
        totals, states = defaultdict(Counter), defaultdict(RepeatHistory)
        for d in ledger:
            key = d["input_key"]
            observed = states[key].observe(d)
            group = "cpu_hit" if key in cpu_hits else "cpu_residual"
            for cohort in (
                "all",
                group,
                inputs[key]["origin"],
                group + "/" + inputs[key]["origin"],
            ):
                totals[cohort].update(observed)
        require(
            set(states) == set(inputs) and totals["all"]["model_draws"] == 5192,
            "Missing neural proposals",
        )
        require(
            totals["all"]["typed_normalized_repeats"] == summary["hit_at"]["32"]["typed_repeats"],
            "Published repeat count disagrees with recount",
        )
        result[arm] = {"draws_sha256": summary["draws_sha256"], "cohorts": dict(totals)}
    return dict(
        schedule_sha256=input_digest,
        cpu_draws_sha256=source["draws_sha256"],
        definition="Same neural token body for the same input, with terminal EOS removed. "
        "Typed normalized repeats also include equivalents of earlier mutation attempts. "
        "These are observed outcomes on the old trajectories; masking changes future draws.",
        results=result,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(baseline(), indent=2, sort_keys=True) + "\n")
