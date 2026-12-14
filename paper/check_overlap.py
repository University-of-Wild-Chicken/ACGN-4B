#!/usr/bin/env python3
"""Recount pooled input coverage and check the paper's mixed set-cover trace."""

import gzip
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "evidence/v3.7"
PINS = {
    "expanded-control/pairs": "a9495c4d0146c72e1511d87b6a105a035fdfb5434482447f7a8348b2dbd47978",
    "expanded-forms/forms": "9dcff9ba949ab9a42faf953d1176ac4410acaff3b195d28e07c618b5e9dac621",
    "sft-mix/comparison/novelty": "336825a085204f588e7a1538d3417f6549e4da47a9fd73195a351b7b6704d9f8",
    "sft-mix/audit/bounded": "5229a761a17c0be417427d041a1d3efec5fecff9849e6dd71511dddff011e0c2",
    "sft-mix/seed-7498/sft-mix/draws": "9ee4dede9f1a14e00a91eddbbb25abdc89941a5cd5b7c6490c0e686e6cca6b45",
}
EXAMPLE = "3a7bc1ebe1a4ba9c2eee4893053f06c7305664b774aecafa0ad806c149615f9c"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rows(name):
    data = (ROOT / f"{name}.jsonl.gz").read_bytes()
    check(sha256(data).hexdigest() == PINS[name], f"Evidence checksum mismatch for {name}")
    return map(json.loads, gzip.decompress(data).splitlines())


def coverage(records):
    inputs = {(r["input_key"], r["origin"]) for r in records}
    return inputs, sum(origin == "alloy4fun" for _, origin in inputs)


def check_trace(hits):
    # Compare with *all* verified solo spellings, even those dropped by strict filtering.
    case = [r for r in hits if r["input_key"] == EXAMPLE]
    solo = [r for r in case if not r["label"].endswith("/sft-mix")]
    mixed = {r["candidate"]: r for r in case if r["label"] == "7498/sft-mix"}
    forms = {
        r["candidate"]: r["scope3"]["candidate_canonical"]
        for r in rows("sft-mix/audit/bounded") if r["input_key"] == EXAMPLE
    }
    solo_forms = {forms[r["candidate"]] for r in solo}
    solo_keys = {r["normalized_candidate"] for r in solo}
    (inventory,) = (r for r in rows("expanded-forms/forms") if r["input_key"] == EXAMPLE)
    check(inventory["complete"], "Incomplete symbolic canonicalization")

    draws = {
        r["ordinal"]: r for r in rows("sft-mix/seed-7498/sft-mix/draws")
        if r["input_key"] == EXAMPLE
    }
    expected = [
        (33, 0, "sft-only", "((no{V0:S0|not(((V0!inS2))=>((V0inS1)))}))"),
        (34, 33, "sft-rlvr", "((S0=(S1+S2)))"),
        (36, 34, "pivot", "(((S0)in((S1+S2))))"),
    ]
    for slot, parent, actor, text in expected:
        d = draws[slot]
        c = d["candidate"]
        check(d["parent_slot"] == parent and "".join(c.split()) == text, f"Wrong edit at {slot}")
        if actor == "pivot":
            check(d["stage"] == "pivot", "Expected a mutation at slot 36")
        else:
            g = d["generation"]
            route = d["stage"], g["policy_arm"], g["conditioning_parent_slot"]
            check(route == ("model", actor, parent), f"Wrong conditioning at {slot}")
        hit = mixed[c]
        key = d["normalized_candidate"]
        check(d["discovery"] and hit["strict"] and hit["normalized_candidate"] == key,
              f"Missing verified promotion at {slot}")
        outside = slot != 33
        check(hit["strict_outside"] == outside, f"Wrong strict classification at {slot}")
        check((forms[c] not in inventory["canonical_keys"]) == outside, f"Wrong support at {slot}")
        check((forms[c] not in solo_forms) == outside, f"Wrong solo overlap at {slot}")
        if outside:
            check(key not in solo_keys, f"Solo search also verified the key at {slot}")
    check(forms[draws[34]["candidate"]] != forms[draws[36]["candidate"]], "Collapsed set-cover forms")


def main():
    hits = [r for r in rows("sft-mix/comparison/novelty") if r["surviving"]]
    runs = {f"{s}/{p}" for s in (7497, 7498, 7499) for p in ("sft-only", "sft-rlvr", "sft-mix")}
    check({r["label"] for r in hits} == runs, "Unexpected run cohort")
    neural, nh = coverage(hits)
    symbolic, sh = coverage(r for r in rows("expanded-control/pairs")
                            if r["pooled_stress"] in {"passed_all_stress_bounds", "outside_selection"})
    check((len(neural), nh, len(symbolic), sh) == (325, 199, 341, 207), "Changed pooled coverage")
    check(not neural - symbolic, "Found a neural hit on an additional input")
    check_trace(hits)
    print(f"Nine runs reached {len(neural)} inputs ({nh} human), all among the {len(symbolic)} "
          f"({sh} human) reached by expanded symbolic search. Zero additional inputs.")
    print("Seed 7498, SFT 33 -> RLVR 34 -> mutation 36. Only 34 and 36 are strict escapes "
          "with forms absent from symbolic support and all solo hits.")


if __name__ == "__main__":
    main()
