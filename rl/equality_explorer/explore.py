"""Bounded breadth-first exploration of solver-checked formula rewrites."""
import argparse
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import random

import torch

from .policy import Prompt, menu_logits, menu_options, mixed_precision, sample_candidates
from .proposals import proposal_candidates
from .vocab import lex
from .data import alpha_key


def trial_seed(seed, *parts):
    value = json.dumps([seed, *parts], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big") % (2**63)


def select_rows(path, limit, split, seed):
    # Round-robin across source families within origin and origins within cohort.
    # Selection uses only provenance. A missing proposal is a measured failure.
    by_origin = {}
    seen_inputs = set()
    custom_inputs = []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if not split:
                custom_inputs.append(row)
                if limit and len(custom_inputs) == limit:
                    break
                continue
            if row.get("split") != split:
                continue
            key = alpha_key(row["context"] + " " + row["source"])
            if key in seen_inputs:
                continue
            seen_inputs.add(key)
            origin = row.get("origin", "input")
            group = row.get("group", origin)
            by_origin.setdefault(origin, {}).setdefault(group, []).append(row)
    if not split:
        if not custom_inputs:
            raise ValueError("No custom inputs supplied")
        return custom_inputs
    rng = random.Random(seed)
    origins = []
    for _, groups in sorted(by_origin.items()):
        queues = []
        for _, rows in sorted(groups.items()):
            rng.shuffle(rows)
            queues.append(deque(rows))
        rng.shuffle(queues)
        origins.append(deque(queues))
    origins = deque(origins)
    selected = []
    while origins and (not limit or len(selected) < limit):
        groups = origins.popleft()
        rows = groups.popleft()
        selected.append(rows.popleft())
        if rows:
            groups.append(rows)
        if groups:
            origins.append(groups)
    if not selected:
        raise ValueError("No input rows selected")
    return selected


def normalize(formula):
    try:
        return " ".join(lex(formula))
    except ValueError:
        return formula.strip()


def explore_one(model, verifier, row, arm, args):
    context, root = row["context"], row["source"]
    seen = {normalize(root)}
    seen_ast = set()
    frontier = deque([(root, 0)])
    records = []
    checks = {}
    accepted = []
    expansions = 0
    cache_hits = 0

    def verify(source, candidate):
        nonlocal cache_hits
        key = (normalize(source), normalize(candidate))
        if key in checks:
            cache_hits += 1
            return checks[key]
        result = verifier.score(context, source, candidate)
        checks[key] = result
        return result

    while frontier and expansions < args.expansions:
        source, depth = frontier.popleft()
        if depth >= args.depth:
            continue
        expansions += 1
        seed = trial_seed(args.seed, row["id"], depth, normalize(source))
        torch.manual_seed(seed)
        rng = random.Random(seed)
        try:
            prompt = Prompt.read(context, source)
        except ValueError as error:
            records.append(dict(parent=source, depth=depth, status="invalid_input", detail=str(error)))
            continue
        if len(prompt.ids()) > model.config.positions:
            records.append(dict(parent=source, depth=depth, status="prompt_too_long"))
            continue
        proposals = []
        if arm in {"open", "hybrid"}:
            candidates = sample_candidates(model, context, source, args.samples,
                                           args.max_new_tokens, args.temperature)
            proposals.extend(("open", candidate) for candidate in candidates)
        if arm in {"menu", "uniform", "hybrid"}:
            options, edits = menu_options(model, prompt, proposal_candidates(source))
            count = min(args.samples, len(options))
            if arm == "uniform":
                candidates = rng.sample(options, count)
            elif count:
                with torch.no_grad(), mixed_precision(model):
                    logits = menu_logits(model, prompt, edits) / args.temperature
                    order = torch.multinomial(logits.softmax(-1), count, replacement=False)
                candidates = [options[i] for i in order.tolist()]
            else:
                candidates = []
            proposals.extend(("uniform" if arm == "uniform" else "menu", c) for c in candidates)
        if not proposals:
            records.append(dict(parent=source, depth=depth, status="empty_menu"))
        for mode, candidate in proposals:
            result = verify(source, candidate)
            record = dict(parent=source, candidate=candidate, depth=depth + 1,
                          proposal_mode=mode, result=result)
            records.append(record)
            if result["accepted"] and normalize(candidate) not in seen:
                root_result = verify(root, candidate) if depth else result
                record["root_check"] = root_result
                ast = root_result.get("candidate_ast_sha256")
                if root_result["accepted"] and ast and ast not in seen_ast:
                    seen.add(normalize(candidate))
                    seen_ast.add(ast)
                    accepted.append(dict(formula=candidate, depth=depth + 1,
                                         ast_sha256=ast, canonical=root_result["candidate_canonical"],
                                         canonical_equal=root_result["canonical_equal"]))
                    if depth + 1 < args.depth:
                        frontier.append((candidate, depth + 1))
    return dict(id=row["id"], origin=row.get("origin"), group=row.get("group"), arm=arm,
                context=context, source=root, status="verified" if accepted else "no_verified_rewrite",
                output=accepted[0]["formula"] if accepted else None,
                expansions=expansions, verifier_calls=len(checks),
                cache_hits=cache_hits, accepted=accepted, attempts=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--classes", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New JSONL file")
    parser.add_argument("--split", default="test", help="Pass an empty string for custom inputs")
    parser.add_argument("--rows", type=int, default=0, help="Maximum input rows, zero for all")
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--expansions", type=int, default=3)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=271828)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--arms", nargs="+", choices=("hybrid", "menu", "uniform", "open"),
                        default=["hybrid"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.rows < 0 or min(args.depth, args.expansions, args.samples, args.max_new_tokens) < 1:
        parser.error("row limit must be nonnegative and search budgets must be positive")
    from .train import load_policy
    from .verifier import Verifier
    model = load_policy(args.checkpoint, device=args.device)
    model.eval()
    rows = select_rows(args.data, args.rows, args.split, args.seed)
    summary = {arm: Counter() for arm in args.arms}
    with args.output.open("x", buffering=1) as out, Verifier(args.classes, args.source_root) as verifier:
        for row in rows:
            for arm in args.arms:
                result = explore_one(model, verifier, row, arm, args)
                out.write(json.dumps(result, sort_keys=True) + "\n")
                accepted = result["accepted"]
                counts = summary[arm]
                counts["inputs"] += 1
                counts["solved"] += bool(accepted)
                counts["accepted_formulas"] += len(accepted)
                counts["distinct_canonical_from_root"] += len({
                    x["canonical"] for x in accepted if x["canonical_equal"] is False
                })
                counts["inputs_with_depth_two"] += any(x["depth"] >= 2 for x in accepted)
                counts["calls"] += result["verifier_calls"]
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
