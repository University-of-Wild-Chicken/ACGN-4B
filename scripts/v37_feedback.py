"""A bounded previous-attempt diagnostic on the unchanged v3.7 frontier policy."""

from collections import Counter
from hashlib import sha256
from unittest.mock import patch

from audit_pivot32 import read, require, rows
import frontier_model as base
import residual_feedback_audit as replay
from rl.equality_explorer.hybrid_neural import make_prompt, prompt_digest

ARMS = ("control", "diagnostic")


def failure(d):
    """Only the immediately preceding neural attempt may supply a message.

    A possible discovery is unresolved, not a rejection. A cache hit has no
    new solver result. Avoid manufacturing SAT evidence for either case.
    """
    require(d["stage"] == "model", "Symbolic attempt used for feedback")
    if d["discovery"] or d["possible_discovery"]:
        return None
    v = d.get("verification") or {}
    checks = [v, *(d.get("scopes4_5") or [])]
    if any(
        c.get("solver") == "sat4j" and c.get("status") == "COUNTEREXAMPLE" and c.get("counterexample") is True
        for c in checks
    ):
        tag = "SAT counterexample"
    elif d.get("evidence_ordinal") is not None or d["reason"] in {"excluded_surface", "excluded_normalized"}:
        tag = "repeated attempt"
    elif d["typed"] is False:
        tag = "invalid predicate"
    elif d["reason"] == "input":
        tag = "same as the input"
    elif d["reason"] == "teacher":
        tag = "known rewrite"
    elif (
        d["reason"] == "candis"
        and v.get("accepted") is True
        and v.get("counterexample") is False
        and (v.get("canonical_equal") is True or v.get("command_rules"))
    ):
        tag = "collapsed by CanDis"
    else:
        tag = "unverified attempt"
    return dict(tag=tag, candidate=d["candidate"], slot=d["ordinal"])


def feedback_source(source, attempt, parent):
    lines = [source]
    if parent:
        lines.append("Verified equivalent\n" + parent["candidate"])
    lines.extend(
        [
            "Previous attempt (" + attempt["tag"] + ")\n" + attempt["candidate"],
            "Return a different predicate equivalent to the original.",
        ]
    )
    return "\n\n".join(lines)


def compose(policy, row, history, chosen, slot, attempt):
    """Keep exact training demonstrations, target, width and previous output.

    Fit a verified pivot with feedback first. If none fits, prefer the exact
    diagnostic on its own. Never truncate an attempt or drop a demonstration.
    """
    ordinary = base.FrontierPolicy.prompt(policy, row, history, chosen, slot)
    if attempt is None:
        return ordinary, dict(mode="base")
    require(0 < attempt["slot"] < slot, "Feedback is not in the past")
    _, examples, width, _ = ordinary
    _, _, retrieval = policy.original(row)
    receipt = dict(
        tag=attempt["tag"],
        previous_slot=attempt["slot"],
        candidate_sha256=sha256(attempt["candidate"].encode()).hexdigest(),
    )
    for parent in [*reversed(history), None]:
        text = feedback_source(row["source"], attempt, parent)
        try:
            ids, shown = make_prompt(
                policy.tokenizer, {**row, "source": text}, retrieval, width + base.HORIZON, base.HORIZON
            )
        except ValueError as error:
            if str(error) not in (
                "Prompt exceeds context",
                "No retrieved example fits the registered context",
            ):
                raise
            continue
        if shown == examples and len(ids) <= width:
            mode = "feedback-with-pivot" if parent else "feedback"
            return (ids, shown, width, parent), dict(mode=mode, **receipt)
    return ordinary, dict(mode="omitted-length", **receipt)


class FeedbackPolicy(base.FrontierPolicy):
    """Generation, sampling, exclusion masks and observation are inherited unchanged."""

    def __init__(self, *args, arm, **kwargs):
        super().__init__(*args, **kwargs)
        require(arm in ARMS, "Unknown feedback arm")
        self.enabled = arm == "diagnostic"
        self.last = {}
        self.receipts = {}

    def observe(self, draw):
        super().observe(draw)
        if self.enabled and draw["stage"] == "model":
            self.last[draw["input_key"]] = failure(draw)

    def prompt(self, row, history, chosen, slot):
        k = row["input_key"]
        result, note = compose(self, row, history, chosen, slot, self.last.get(k))
        self.receipts[k, slot] = note
        return result

    def generate_many(self, requests):
        proposals = super().generate_many(requests)
        for (row, _, _, _, slot), item in zip(requests, proposals, strict=True):
            item["diagnostic"] = self.receipts.pop((row["input_key"], slot))
        return proposals


def feedback_plan(draws, enabled):
    """Rebuild feedback from raw ordered verdicts, never from generated metadata."""
    last = {}
    for d in draws:
        if d["stage"] != "model":
            continue
        k = d["input_key"]
        yield d, last.get(k)
        if enabled:
            last[k] = failure(d)


def raw_prompt(row, tokenizer, index):
    """Direct, unconditional prompt without the frontier or the new wrapper."""
    retrieval = dict(id=row["id"], input_key=row["input_key"], examples=index.search(row))
    ids, examples = make_prompt(tokenizer, row, retrieval, base.CONTEXT, base.HORIZON)
    return ids, examples, min(base.CONTEXT - base.HORIZON, len(ids) + base.PIVOT_RESERVE)


def audit_prompts(screen, folder, tokenizer, stops, index, registration):
    """Run the original independent path and chronological-cost auditor with this prompt."""
    arm = read(folder / "protocol.json")["arm"]
    require(arm in ARMS, "Wrong arm")
    attempts = {}
    raw = {}
    counts, tags = Counter(), Counter()
    for d, prior in feedback_plan(rows(folder / "draws.jsonl.gz"), arm == "diagnostic"):
        key = d["input_key"], d["ordinal"]
        require(key not in attempts, "Repeated neural ordinal")
        attempts[key] = prior, d["generation"]["diagnostic"], d["model_ordinal"]

    class ReplayPolicy(base.FrontierPolicy):
        def prompt(self, row, history, chosen, slot):
            k = row["input_key"]
            prior, receipt, ordinal = attempts.pop((k, slot))
            rendered, note = compose(self, row, history, chosen, slot, prior)
            require(note == receipt, "Previous-attempt receipt differs from the verified history")
            ids, examples, width, parent = rendered
            if k not in raw:
                raw[k] = raw_prompt(row, tokenizer, index)
            original, demos, reserved = raw[k]
            require(demos == examples and reserved == width, "Changed width or BM25 demos")
            if ordinal == 1:
                require(
                    not history and parent is None and prior is None and ids == original,
                    "First prompt differs from unconditional untuned BM25",
                )
            counts[note["mode"]] += 1
            if note["mode"] in {"feedback", "feedback-with-pivot"}:
                tags[note["tag"]] += 1
            return rendered

    budget = sum(screen.budgets.values())
    with patch.object(replay, "GPU_DRAWS", budget), patch.object(replay, "FrontierPolicy", ReplayPolicy):
        result = replay.check(screen, folder, tokenizer, stops, index=index, registration=registration)
    require(
        not attempts and set(raw) == set(screen.budgets) and sum(counts.values()) == budget,
        "Incomplete diagnostic replay",
    )
    result.update(
        feedback_modes=dict(counts),
        feedback_tags=dict(tags),
        unconditional_first=len(raw),
        original_prompts_sha256=prompt_digest(sorted((k, *v) for k, v in raw.items())),
    )
    return result


def matched_batches(control, diagnostic):
    """Match every device batch and source of randomness. Only prompts may differ after turn one."""
    fields = ("seed", "bm25_example_ids", "model_ordinal", "decoder_batch", "batch_size", "padded_width")
    first = ("prompt_sha256", "prompt_tokens", "blocked_tokens_sha256", "blocked_token_sequences")
    for left, right in zip(control, diagnostic, strict=True):
        require(
            all(left[k] == right[k] for k in ("input_key", "ordinal", "model_ordinal", "seed")),
            "Unequal slot, input or seed plan",
        )
        if left["model_ordinal"] is None:
            continue
        a, b = left["generation"], right["generation"]
        require(all(a[f] == b[f] for f in fields), "Paired batch width, BM25 examples or stream differ")
        require(a["diagnostic"] == {"mode": "base"}, "Control received diagnostic feedback")
        if left["model_ordinal"] == 1:
            require(
                all(a[f] == b[f] for f in first) and b["diagnostic"] == {"mode": "base"},
                "Unmatched first prompt or initial token mask",
            )


def check_pair(seed_folder):
    control, diagnostic = (seed_folder / arm for arm in ARMS)
    reports = [read(folder / "prompt-audit.json") for folder in (control, diagnostic)]
    require(
        reports[0]["original_prompts_sha256"] == reports[1]["original_prompts_sha256"]
        and all(r["unconditional_first"] == 146 for r in reports),
        "Unverified first prompts",
    )
    matched_batches(rows(control / "draws.jsonl.gz"), rows(diagnostic / "draws.jsonl.gz"))
