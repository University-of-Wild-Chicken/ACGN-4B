"""Online v3.7 RLOO oracle for an embargo-checked, one-visit curriculum."""

import math
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

from audit_pivot32 import eligible_at_three, equivalent, outside, require, rows
from escape_families.stress import CARDINALITY_TESTS
from frontier_meter import meter
from v37_audit_native import PIPELINE, RELEASE, SEMANTIC, term_worker, workers
from v37_embargo import OUT as EMBARGO
from v37_embargo import check as check_embargo
from v37_timeout import checked_with_counterexample

from rl.equality_explorer.qlora_oracle import input_key

RECIPE = dict(
    typed=0.1,
    malformed=-1.0,
    typed_repeat_unit=1.0,
    trivial=0.25,
    nontrivial=2.0,
    unrestricted_bonus=1.0,
    stress=list(map(list, CARDINALITY_TESTS)),
    scopes=[3, 4, 5],
    baseline="RLOO then cap all ineligible advantages at zero",
    coverage="Once per contextual input, normalized novelty split equally among eligible aliases of the highest tier. Reject the entire key if a stress mismatch exists.",
)


def passes_stress(tests, required):
    expected = list(CARDINALITY_TESTS) if required else []
    return [(t.get("scope"), t.get("bitwidth")) for t in tests] == expected and all(
        t.get("solver") == "sat4j"
        and t.get("mismatch") is False
        and t.get("status") not in {"timeout", "worker_failure"}
        for t in tests
    )


def tier(q):
    if not q or not q.get("proved"):
        return 0.0
    if q.get("trivial"):
        return RECIPE["trivial"]
    if not q.get("nontrivial") or q.get("flags"):
        return 0.0
    return RECIPE["nontrivial"] + (
        RECIPE["unrestricted_bonus"] if q.get("unconditional") else 0.0
    )


def group_credit(scores, repeat_scale):
    """Pool typed repeats, normalization vetoes and a single quality award per key."""
    typed = defaultdict(list)
    for item in scores:
        key = item["normalized_candidate"]
        resolved = key is not None and not item.get("unresolved")
        if resolved:
            require(
                item["verification"]["typed"], "Ill-typed output has a normalized key"
            )
            typed[key].append(item)
        item.update(
            repeat_reward=0.0,
            quality_reward=0.0,
            can_reinforce=False,
            reward=RECIPE["typed"]
            if resolved and not item["blocked"]
            else RECIPE["malformed"],
        )
    repeated = sum(len(g) - 1 for g in typed.values())
    count = sum(map(len, typed.values()))
    for g in typed.values():
        repeat = (
            -RECIPE["typed_repeat_unit"]
            * math.fsum(
                min(2.0, repeat_scale * (2.0 - 1.0 / j)) for j in range(1, len(g))
            )
            / len(g)
        )
        veto = any(
            x["stress_required"] and not passes_stress(x["stress"], True) for x in g
        )
        for x in g:
            x.update(repeat_reward=repeat, group_size=len(g), pooled_stress_veto=veto)
            x["reward"] = (-1.0 if veto else x["reward"]) + repeat
        eligible = [x for x in g if not veto and x["eligible"] and not x["blocked"]]
        award = max((tier(x["quality"]) for x in eligible), default=0.0)
        if award:
            credited = [x for x in eligible if tier(x["quality"]) == award]
            for x in credited:
                x["quality_reward"] = award / len(credited)
                x["reward"] += x["quality_reward"]
                x["can_reinforce"] = True
    new = (
        min(2.0, max(0.5, repeat_scale + 0.25 * (repeated / count - 0.5)))
        if count
        else repeat_scale
    )
    return dict(
        typed_draws=count,
        typed_repeats=repeated,
        repeat_scale=repeat_scale,
        next_repeat_scale=new,
    )


class HardOracle(ExitStack):
    def __init__(self):
        super().__init__()
        check_embargo()
        self.refs = {}
        for row in rows(EMBARGO / "training-reference-proof.jsonl.gz"):
            self.refs[row["input_key"]] = dict(
                source=row["source"]["normalized_sha256"],
                source_ast=row["source"]["ast_sha256"],
                teachers=sorted(
                    {x["normalization"]["normalized_sha256"] for x in row["teachers"]}
                ),
                members=row["members"],
            )
        self.repeat_scale = 1.0
        self.visited = set()

    def __enter__(self):
        super().__enter__()
        try:
            tmp = Path(self.enter_context(tempfile.TemporaryDirectory()))
            self.norm, self.strict, self.wider = self.enter_context(workers())
            self.request = self.enter_context(term_worker(tmp))
            # All workers spawn lazily. Compile the Java helpers before instrumenting JVMs.
            self.meter = self.enter_context(meter(tmp, RELEASE))
            self.attempts = []
            original = self.strict.score

            def observed(*args):
                result = original(*args)
                self.attempts.append(
                    dict(status=result["status"], typed=result["typed"])
                )
                return result

            self.strict.score = observed
        except BaseException:
            self.close()
            raise
        return self

    def state_dict(self):
        return dict(repeat_scale=self.repeat_scale, visited=sorted(self.visited))

    def load_state_dict(self, state):
        require(
            0.5 <= state["repeat_scale"] <= 2.0
            and set(state["visited"]) <= self.refs.keys(),
            "Invalid oracle checkpoint",
        )
        self.repeat_scale = state["repeat_scale"]
        self.visited = set(state["visited"])

    def score(self, row, text, ref):
        self.attempts.clear()
        v = checked_with_counterexample(self.strict, row, text, SEMANTIC)
        blocked = any(t["status"] in ("TIMEOUT", "WORKER_ERROR") for t in self.attempts)
        item = dict(
            candidate=text,
            verification=v,
            attempts=list(self.attempts),
            normalized_candidate=None,
            unresolved=[],
            stress_required=False,
            stress=[],
            quality=None,
            eligible=False,
            blocked=blocked,
            scopes4_5=[],
        )
        if not v["typed"]:
            return item
        require(
            v.get("status") not in {"TIMEOUT", "WORKER_ERROR"},
            "Timeout or failed native worker lacks a concrete rejection",
        )
        n = self.norm.normalize(row["context"], text)
        require(
            v.get("candidate_ast_sha256", n["ast_sha256"]) == n["ast_sha256"]
            and v.get("source_ast_sha256", ref["source_ast"]) == ref["source_ast"],
            "Native parse mismatch",
        )
        key = n["normalized_sha256"]
        item.update(
            normalized_candidate=key,
            unresolved=n.get("unresolved_obligations", []),
            normalization=n,
        )
        if (
            blocked
            or item["unresolved"]
            or v.get("canonical_status")
            or v.get("status")
            in {"HIGHER_ORDER_UNSUPPORTED", "SOLVER_ERROR", "REWARDER_ERROR"}
        ):
            item["blocked"] = True
            return item
        case = dict(scope3=v, normalized_candidate=key)
        allowed = (
            eligible_at_three(case, ref)
            and outside(v)
            and v.get("pipeline") == PIPELINE
        )
        args = dict(
            id=row["id"], source=row["source"], context=row["context"], candidate=text
        )
        if "#" in text or "#" in row["source"]:
            item["stress_required"] = True
            item["stress"] = [
                self.request(deadline=60, **args, scope=s, bitwidth=w)
                for s, w in CARDINALITY_TESTS
            ]
            if not passes_stress(item["stress"], True):
                item["blocked"] = True
                return item
        if not allowed:
            return item
        more = self.wider.check(args)["checks"]
        item["scopes4_5"] = more
        if len(more) != 2 or not all(
            equivalent(r, s) for r, s in zip(more, [4, 5], strict=True)
        ):
            item["blocked"] = True
            return item
        from v37_law_quality import certify, concise

        ast = self.request(**args)
        require(
            ast["candidate"]["sha256"] == n["ast_sha256"]
            and ast["source"]["sha256"] == ref["source_ast"],
            "Law checker parsed a different endpoint",
        )
        item["quality"] = concise(
            certify(row["context"], ast["source"]["tree"], ast["candidate"]["tree"])
        )
        item["eligible"] = True
        return item

    def score_group(self, row, texts):
        k = row["input_key"]
        require(
            k in self.refs
            and input_key(row) == k
            and k not in self.visited
            and len(texts) in (8, 16),
            "Unregistered or repeated training group",
        )
        ref = self.refs[k]
        require(
            ref["source"] == row["source_norm"]
            and row["id"] in ref["members"]
            and sorted(row["teacher_keys"]) == ref["teachers"],
            "Training exclusions changed",
        )
        start = self.meter()
        scores = [None] * len(texts)
        for i in sorted(range(len(texts)), key=texts.__getitem__):
            scores[i] = self.score(row, texts[i], ref)
        metrics = group_credit(scores, self.repeat_scale)
        self.repeat_scale = metrics["next_repeat_scale"]
        self.visited.add(k)
        metrics.update(
            {name: value - start[name] for name, value in self.meter().items()}
        )
        return scores, metrics
