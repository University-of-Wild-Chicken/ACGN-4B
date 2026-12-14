#!/usr/bin/env python3
"""Reconstruct first-promotion paths from the nine frozen searches, then render their counts."""

from collections import Counter, defaultdict
import gzip
from io import BytesIO
import json

from render_followup import MIX, PAPER, SEEDS, sealed

POLICIES = {"sft-only": "SFT", "sft-rlvr": "RLVR child", MIX: "50/50 mix"}


def check(test, message):
    if not test:
        raise ValueError(message)


def rows(study, file):
    with gzip.GzipFile(fileobj=BytesIO(sealed(study, file + ".jsonl.gz"))) as data:
        yield from map(json.loads, data)


def pair(row):
    return row["input_key"], row["normalized_candidate"]


def symbolic_sets():
    inventory = {(r["input_key"], n) for r in rows("expanded-support", "support") for n in r["keys"]}
    inventory.update(pair(r) for r in rows("expanded-control", "generated") if r["normalized_candidate"])
    hits = {
        pair(r) for r in rows("expanded-control", "pairs")
        if r["pooled_stress"] in {"outside_selection", "passed_all_stress_bounds"}
    }
    check(len(inventory) == 162918 and len(hits) == 1934 and hits <= inventory, "Symbolic census changed")
    return inventory, hits


def draw_paths(arm, seed):
    # Reconstruct before filtering. An ancestor can have lost credit in the later stress checks.
    by_slot, paths = {}, {}
    inputs = set()
    slots = models = 0
    for d in rows(arm, f"seed-{seed}/{arm}/draws"):
        slots += 1
        k, slot, parent = d["input_key"], d["ordinal"], d["parent_slot"]
        inputs.add(k)
        if d["stage"] == "model":
            models += 1
            parent = d["generation"]["conditioning_parent_slot"]
            check(parent == d["parent_slot"], "Mismatch between prompt and recorded parent")
        if not d["discovery"]:
            continue
        check(parent < slot and (k, slot) not in by_slot and pair(d) not in paths, "Bad promotion")
        chain = by_slot[k, parent] if parent else []
        paths[pair(d)] = (d["candidate"], d["stage"], chain)
        node = dict(slot=slot, stage=d["stage"], normalized_candidate=d["normalized_candidate"])
        by_slot[k, slot] = [*chain, node]
    check((len(inputs), slots, models) == (409, 20768, 5192), "Wrong search budget")
    return paths


def recount():
    inventory, verified = symbolic_sets()
    quality = {}
    for q in rows(MIX, "audit/quality"):
        identity = q["input_key"], q["candidate"]
        check(identity not in quality, "Duplicate quality record")
        quality[identity] = q
    searches = defaultdict(dict)
    for r in rows(MIX, "comparison/novelty"):
        run = searches[r["label"]]
        check(r["surviving"] and pair(r) not in run, "Expected one record per surviving pair and run")
        run[pair(r)] = r

    paths_by_pair, categories = defaultdict(list), {}
    audited_gaps = 0
    table = {}
    for arm in POLICIES:
        human = defaultdict(list)
        total = via = 0
        for seed in SEEDS:
            paths = draw_paths(arm, seed)
            surviving = searches.pop(f"{seed}/{arm}")
            for p, r in surviving.items():
                candidate, stage, ancestors = paths[p]
                check((candidate, stage, ancestors) == (r["candidate"], r["stage"], r["ancestors"]),
                      "Novelty record disagrees with draw ancestry")
                check(r["outside_support"] == (p not in inventory), "Wrong inventory membership")
                if not r["strict_outside"]:
                    continue
                k, _ = p
                direct = stage == "model"
                check(r["strict"] and p not in inventory and r["direct"] == direct
                      and r["strict_direct_outside"] == direct and r["strict_descendant_outside"] != direct,
                      "Wrong strict attribution")
                q = quality[k, candidate]
                category = q["category"]
                check(pair(q) == p and q["nontrivial"] and q["proved"]
                      and q["unconditional"] == (category == "unconditional")
                      and bool(q["sufficient_constraints"]) == (category == "declaration_guarded")
                      and categories.setdefault(p, category) == category,
                      "Missing proof or inconsistent category across spellings")

                # Neither the original source nor the final strict discovery is an ancestor.
                parents = {(k, a["normalized_candidate"]) for a in ancestors}
                via_inventory = not parents.isdisjoint(inventory)
                # An online parent can subsequently fail the larger-scope audit.
                audited_gaps += int(any(parent not in surviving for parent in parents))
                check(not via_inventory or any(parent in surviving for parent in parents & inventory),
                      "Path has only rejected in-inventory intermediates")
                paths_by_pair[p].append(via_inventory)
                total += 1
                via += via_inventory
                if r["origin"] == "alloy4fun":
                    human[seed, k].append((direct, via_inventory, not parents.isdisjoint(verified)))
        only = [group for group in human.values() if not any(d for d, _, _ in group)]
        table[arm] = (total, via, len(human), len(only),
                      sum(all(v for _, v, _ in group) for group in only),
                      sum(all(h for _, _, h in group) for group in only))

    check(not searches, "Unexpected additional runs")
    check(audited_gaps == 3, "Unexpected number of paths through a vetoed intermediate")
    union = (len(paths_by_pair), len({k for k, _ in paths_by_pair}),
             sum(map(any, paths_by_pair.values())), sum(map(all, paths_by_pair.values())))
    split = Counter(categories.values())
    check(union == (2033, 275, 1099, 1077), "Unexpected pooled strict paths")
    check(split == {"unconditional": 1733, "declaration_guarded": 300}, "Unexpected proof categories")
    check(tuple(map(sum, zip(*table.values()))) == (2767, 1478, 680, 295, 259, 150), "Path totals changed")
    print(f"{union[0]} strict pairs on {union[1]} inputs. {union[2]} have at least one path through "
          f"the inventory and {union[3]} have only such paths. Proof categories {dict(split)}.")
    return table


def render(table):
    lines = [r"""\begin{table*}[t]
\centering\small
\caption{Recorded paths to strict rewrites. Each policy and seed counts separately.
An ancestor is an earlier pivot used for mutation or shown in a model prompt.
The last two columns restrict mutation-only human cases to those where every strict path
used a key in the expanded inventory or, more narrowly, a verified hit of the expanded generator.}
\label{tab:paths}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}
\toprule
& \multicolumn{2}{c}{Strict pair observations} & \multicolumn{4}{c}{Human input observations with a strict rewrite} \\
\cmidrule(lr){2-3}\cmidrule(l){4-7}
Policy & Total & Via inventory & Total & Mutation only & All via inventory & All via verified hits \\
\midrule"""]
    for arm, name in POLICIES.items():
        lines.append(name + "".join(f" & {v:,}" for v in table[arm]) + r" \\")
    lines.append(r"\midrule")
    lines.append("Total" + "".join(f" & {sum(col):,}" for col in zip(*table.values())) + r" \\")
    lines.append(r"""\bottomrule
\end{tabular*}
\end{table*}
""")
    return "\n".join(lines)


def main():
    (PAPER / "path-table.tex").write_text(render(recount()))


if __name__ == "__main__":
    main()
