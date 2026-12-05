"""Score open search with per-input output exclusion and raw-draw hit rates.

Typed spellings share the existing normalized Alloy key; malformed spellings use
their stripped text. Each attempted proposal occupies a slot, including a repeat.
The cohort denominator includes inputs whose mutation menus are empty or exhausted.
"""
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256

from .discovery_audit import native_status
from .open_novelty import INFRA, classify


def surface(text):
    if not isinstance(text, str):
        raise ValueError("Candidate must be a string")
    return text.strip()


@dataclass
class OutputHistory:
    """Cache first exact verdicts separately from the set of confirmed discoveries."""

    evidence: dict = field(default_factory=dict)
    observed_keys: set = field(default_factory=set)
    found: set = field(default_factory=set)
    next_ordinal: int = 1

    def seed(self, row):
        if self.next_ordinal != 1:
            raise ValueError("Cannot seed history after scoring began")
        if any(row.get(k) for k in ("candidates", "normalized_keys", "outputs")):
            raise ValueError("This protocol starts with zero finds per input")

    def observe(self, draw):
        if draw["ordinal"] != self.next_ordinal:
            raise ValueError("Non-contiguous per-input ordinals")
        dst = draw["normalized_candidate"]
        if draw["discovery"]:
            if dst is None or dst in self.found or not draw["exclude_body"]:
                raise ValueError("Missing or duplicate confirmed discovery key")
            self.found.add(dst)
        elif draw["exclude_body"] != (dst in self.found):
            raise ValueError("Exclusion status disagrees with confirmed prior finds")
        self.next_ordinal += 1
        if dst is not None:
            self.observed_keys.add(dst)
        text = surface(draw["candidate"])
        if text not in self.evidence:
            self.evidence[text] = {k: draw[k] for k in (
                "ordinal", "typed", "normalized_candidate", "status", "reason", "possible_discovery")}


class ExclusionOracle:
    """Combine the existing native verifier, normalizer, and larger-scope worker.

    verify(record, candidate) returns a strict scope-three verdict. A recovered
    native verdict with unknown CanDis membership must retain canonical_status
    CANONICAL_ERROR and the underlying strict error. transfer(record, candidate)
    returns the scope-four and scope-five verdicts.
    """

    def __init__(self, records, references, verify, normalize, transfer, history=(), budget=32):
        self.records = {r["input_key"]: r for r in records}
        if not self.records or set(references) != self.records.keys() or budget < 1:
            raise ValueError("Incomplete references or invalid draw budget")
        self.references = references
        self.verify = verify
        self.normalize = normalize
        self.transfer = transfer
        self.budget = budget
        self.histories = {key: OutputHistory() for key in self.records}
        visited = set()
        for row in history:
            key = row["input_key"]
            if key in visited or row["id"] != self.records[key]["id"]:
                raise ValueError("Repeated or mismatched history record")
            self.histories[key].seed(row)
            visited.add(key)

    def score(self, generated):
        key = generated["input_key"]
        row = self.records[key]
        h = self.histories[key]
        ordinal = generated["ordinal"]
        if row["id"] != generated["id"] or ordinal != h.next_ordinal or ordinal > self.budget:
            raise ValueError(f"Invalid proposal ordinal or identity: {key} #{ordinal}")
        text = surface(generated["candidate"])
        result = {k: generated[k] for k in ("id", "input_key", "ordinal", "seed", "candidate")}
        result.update(typed=None, normalized_candidate=None, status=None, verification=None,
                      scopes4_5=None, discovery=False, possible_discovery=False, first_output=False)
        result.update(candidate_sha256=sha256(generated["candidate"].encode()).hexdigest(),
                      exclude_body=False, evidence_ordinal=None)
        if text in h.evidence:
            cached = h.evidence[text]
            for field in ("typed", "normalized_candidate", "status", "possible_discovery"):
                result[field] = cached[field]
            result["evidence_ordinal"] = cached["ordinal"]
            if cached["normalized_candidate"] in h.found:
                result.update(reason="excluded_surface", exclude_body=True, possible_discovery=False)
            else:
                result.update(reason=cached["reason"])
        else:
            self._new_spelling(row, text, result, h)
        h.observe(result)
        return result

    def _new_spelling(self, row, text, result, h):
        v = self.verify(row, text)
        if v["status"] in INFRA:
            raise RuntimeError(f"Native verifier failure at {row['id']}: {v}")
        result.update(verification=v, typed=v["typed"], status=v["status"])
        scoped = classify(v, 0.)
        if not v["typed"]:
            result.update(first_output=True, reason="untyped")
            return
        ref = self.references[row["input_key"]]
        n = self.normalize(row["context"], text)
        if n["ast_sha256"] != v["candidate_ast_sha256"] or ref["source_ast"] != v["source_ast_sha256"]:
            raise ValueError(f"Normalizer and verifier disagree at {row['id']}")
        dst = n["normalized_sha256"]
        obligations = n.get("unresolved_obligations", [])
        result["normalized_candidate"] = dst
        if obligations:
            result["unresolved_normalization"] = obligations
        result["first_output"] = dst not in h.observed_keys
        if dst in h.found:
            result.update(reason="excluded_normalized", exclude_body=True)
            return
        if dst == ref["source"]:
            result["reason"] = "input"
            return
        if dst in ref["teachers"]:
            result["reason"] = "teacher"
            return
        canonical_unknown = v.get("canonical_status") == "CANONICAL_ERROR"
        if not scoped["strict_accepted"]:
            result["reason"] = "scope3_rejected"
            return
        if not (canonical_unknown or scoped["novelty_eligible"]):
            result["reason"] = "candis"
            return
        checks = self.transfer(row, text)
        if any(c["status"] in {"ERROR", "TIMEOUT"} for c in checks):
            raise RuntimeError(f"Larger-scope infrastructure failure at {row['id']}: {checks}")
        result["scopes4_5"] = checks
        if not native_status(checks):
            result["reason"] = "larger_scope_rejected"
        elif canonical_unknown or obligations:
            result.update(possible_discovery=True, reason="undetermined_membership")
        else:
            result.update(discovery=True, exclude_body=True, reason="discovery")


def summarize(records, scored, budget=32, cutoffs=None):
    """Recompute empirical per-predicate hit@k over raw attempt ordinals."""
    if cutoffs is None:
        cutoffs = sorted({k for k in (1, 8, 16, 32, budget) if k <= budget})
    if budget < 1 or not cutoffs or max(cutoffs) > budget or min(cutoffs) < 1:
        raise ValueError("Cutoffs must be inside the budget")
    records = list(records)
    inputs = {r["input_key"]: r["id"] for r in records}
    if not inputs or len(records) != len(inputs):
        raise ValueError("Empty cohort or duplicate input key")
    first = {}
    possible_first = {}
    counts = Counter()
    reasons = Counter()
    slots = Counter()
    discovery_pairs = set()
    possible_pairs = set()
    at_k = {k: Counter() for k in cutoffs}
    for d in scored:
        key = d["input_key"]
        ordinal = d["ordinal"]
        if d["id"] != inputs[key] or ordinal != slots[key] + 1 or ordinal > budget:
            raise ValueError(f"Scored slots do not follow the registered schedule for {key}")
        slots[key] = ordinal
        reason = d["reason"]
        reasons[reason] += 1
        unique = int(d["first_output"])
        counts.update(draws=1, unique_outputs=unique, typed_draws=int(d["typed"] is True),
                      unknown_typing=int(d["typed"] is None),
                      unique_typed_outputs=int(unique and d["typed"] is True),
                      repeat_outputs=1-unique,
                      typed_repeat_draws=int(not unique and d["typed"] is True),
                      duplicates_excluded=int(reason in ("excluded_surface", "excluded_normalized")),
                      cached_spelling_verdicts=int(d.get("evidence_ordinal") is not None),
                      native_spelling_verdicts=int(d["verification"] is not None))
        pair = key, d["normalized_candidate"]
        if d["discovery"]:
            if pair in discovery_pairs or pair[1] is None:
                raise ValueError("Repeated discovery")
            discovery_pairs.add(pair)
            first.setdefault(key, ordinal)
        if d["possible_discovery"]:
            possible_pairs.add(pair)
            possible_first.setdefault(key, ordinal)
        for k in cutoffs:
            if ordinal <= k:
                at_k[k].update(draws=1, unique_outputs=unique, verified_rewrites=int(d["discovery"]))
    exhausted = Counter(slots[k] for k in inputs)
    results = {}
    for k,c in at_k.items():
        hits = sum(ordinal <= k for ordinal in first.values())
        upper = {i for i, o in possible_first.items() if o <= k} | {i for i, o in first.items() if o <= k}
        results[str(k)] = dict(draws=c["draws"], unique_outputs=c["unique_outputs"],
                               discoveries=c["verified_rewrites"], hits=hits, rate=hits/len(inputs),
                               maximum_hits=len(upper))
    return dict(complete=True, inputs=len(inputs), budget=budget, counts=dict(counts),
                reasons=dict(reasons), hit_at=results, distinct_verified=len(discovery_pairs),
                possible_additional_pairs=len(possible_pairs-discovery_pairs),
                inputs_below_budget=sum(n for draws,n in exhausted.items() if draws<budget),
                draws_per_input_histogram=dict(sorted(exhausted.items())),
                first_hit=first, first_possible_hit=possible_first)
