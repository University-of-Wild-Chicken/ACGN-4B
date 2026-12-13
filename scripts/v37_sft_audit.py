"""Joint native replay on the SFT replica and the four previously sealed fresh-seed controls."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_pivot32 import canonical, file_hash, read, require, rows, write
from v37_audit_native import publish_rows
from v37_next_compare import FRESH, HARD, ORIGINAL, count_runs, estimate, groups_for, ledger, proofs
from v37_next_native import PASS, seal, validate
from v37_sft_search import (
    STUDY,
    ARM,
    CONTROLS,
    registration,
    registry,
    check_protocol,
    verify_checkpoint,
)
from v37_control_novelty import GEN, OUT, DESIGN, excluded

NAMES = {
    "untuned": "Untuned",
    "rloo-all": "Standard",
    "hard-a": "Hard A",
    "hard-b": "Hard B",
    ARM: "SFT-only replica",
}


def preflight():
    require(file_hash(OUT / "design.json") == DESIGN, "Protocol drift")
    verify_checkpoint(STUDY, matched_replica=True)
    design = registration(STUDY, matched_replica=True)
    entries, digest = registry(STUDY, design)
    for seed in FRESH:
        folder = STUDY / f"seed-{seed}" / ARM
        validate(folder)
        check_protocol(STUDY, folder, seed, ARM, entries[ARM], digest)
    require(tuple(design["seeds"]) == FRESH, "Changed seeds")
    return design


def compare(folder, native):
    design = preflight()
    arms = (*CONTROLS, ARM)
    runs = {f"{s}/{a}": (HARD if a != ARM else STUDY, s, a) for s in FRESH for a in arms}
    contrasts = [tuple(c.split(" minus ")) for c in design["contrasts"]]
    veto_sources = [
        GEN,
        ORIGINAL,
        HARD,
        HARD.parent / "diagnostic-feedback",
        HARD.parent / "untuned-residual",
    ]
    for d in veto_sources:
        validate(d)
    veto = excluded(
        [
            d / ("pairs.jsonl.gz" if d in (ORIGINAL, GEN) else "audit/pairs.jsonl.gz")
            for d in veto_sources
        ]
    )
    inputs, refs, support, data, claims, surfaces, incidents, adapters = ledger(runs)
    require(len(inputs) == 409 and len(data) == 15, "Incomplete five-policy comparison")
    print(
        "Replayed allocations, seed matching, exclusions, ancestry and claims. Spellings:",
        len(surfaces),
        flush=True,
    )
    status, quality, border = proofs(folder, inputs, refs, claims, surfaces, incidents, native)
    extra = sorted(set(status) & veto)
    changes = [
        dict(input_key=k, normalized_candidate=n, previous=status[k, n])
        for k, n in extra
        if status[k, n] in PASS
    ]
    for p in extra:
        if status[p] in PASS:
            status[p] = "counterexample"
    metrics, curves = count_runs(inputs, data, claims, status, quality)
    estimates = estimate(metrics, groups_for(inputs), arms, FRESH, contrasts)
    prior = read(HARD / "audit/summary.json")
    for a in CONTROLS:
        require(adapters[a] == prior["adapters"][a], "Prior checkpoint changed")
    for label in data:
        if label in prior["runs"]:
            old, new = prior["runs"][label], metrics[label]
            for field in ["typed", "typed_repeats", "sat_calls", "wall_s", "cuda_stream_s"]:
                require(old[field] == new[field], "Reference ledger mismatch")
            require(new["pairs"] <= old["pairs"], "Previously refuted pairs recovered")
    summary = dict(
        runs={l: {k: v for k, v in m.items() if k != "by_input"} for l, m in metrics.items()},
        estimates=estimates,
        adapters=adapters,
        verdicts=dict(Counter(status.values())),
        additional_vetoes=changes,
        borderline=border,
        incidents=len(incidents),
        sources={p.name: file_hash(p / "SHA256SUMS") for p in veto_sources},
        training_stamp=design["training"],
        design_sha256=file_hash(STUDY / "design.json"),
        audit_scripts={
            p.name: file_hash(p)
            for p in [
                Path(__file__),
                Path(__file__).with_name("v37_next_compare.py"),
                Path(__file__).with_name("v37_control_novelty.py"),
            ]
        },
    )
    pairs = [
        dict(
            input_key=k,
            id=inputs[k]["id"],
            origin=inputs[k]["origin"],
            normalized_candidate=n,
            outside_full_root_menu=n not in support[k],
            pooled_stress=status[k, n],
            arms=traces,
        )
        for (k, n), traces in sorted(claims.items())
    ]
    attribution = [
        dict(label=label, input_key=k, **dict(v))
        for label, m in metrics.items()
        for k, v in m["by_input"].items()
    ]
    for name, obj in [("pairs", pairs), ("resource-curves", curves), ("per-input", attribution)]:
        path = folder / (name + ".jsonl.gz")
        if native:
            publish_rows(path, obj)
        require(canonical(list(rows(path))) == canonical(obj), f"Inconsistent {name}")
    if native:
        write(folder / "summary.json", summary)
    require(read(folder / "summary.json") == summary, "Changed summary")
    return summary


def report(s):
    t = read(STUDY / "training" / ARM / "report.json")
    d = t["drift"]
    lines = [
        "# SFT-only replica on the 409 CanDis v3.7 CPU misses",
        "",
        "The original pre-RLVR checkpoint was overwritten during training. The supervised replica "
        "started from the identical initializer and used all 10,926 expert targets in the identical "
        "order with the original prompts and masks. It stopped after 2,732 supervised optimizer steps. "
        "The checkpoint was sealed before the first held-out draw. No further RLVR updates were run.",
        "",
        f"The first forward pass matched. The gradient norm changed from {d['original_step_one_gradient_norm']} "
        f"to {d['replica_step_one_gradient_norm']}. Step two loss changed from {d['original_step_two_loss']} "
        f"to {d['replica_step_two_loss']}. This is consistent with CUDA BF16 backward nondeterminism. "
        "Training variation remains part of any difference between the SFT replica and B.",
        "",
        "| Checkpoint | SHA-256 |",
        "|---|---|",
        f"| Original parent tensors | `{t['original_rest_adapter_sha256']}` |",
        f"| Replica tensors | `{t['rest_adapter_sha256']}` |",
        f"| Saved replica safetensors file | `{t['adapter_sha256']}` |",
        "",
        "The tensor digest hashes sorted names, dtypes, shapes and tensor bytes. "
        "The last row hashes the serialized file. [Training receipt](training/sft-only/report.json) "
        "and [adapter](training/sft-only/adapter/) are preserved.",
        "",
        "## Matched results",
        "",
        "All three search seeds were previously used for the four reference policies. Only SFT-only "
        "was newly sampled. Each run used the sealed 409-input allocation of 5,192 neural and "
        "15,576 symbolic slots. Human inputs have denominator 217. The filter requires a Z3 proof "
        "without the Phase 1 artifacts. Direct pivots count first promotions by the model. Repeats "
        "are measured among typed neural outputs, including prior CPU history.",
        "",
        "| Seed | Policy | Typed | Repeats | Pairs | Direct | Humans | Human pivots | Filtered | Wall s | SAT | CUDA s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed in FRESH:
        for arm in NAMES:
            m = s["runs"][f"{seed}/{arm}"]
            lines.append(
                f"| {seed} | {NAMES[arm]} | {m['typed_rate']:.2%} | {m['typed_repeat_rate']:.2%} | "
                f"{m['pairs']} | {m['direct']} | {m['human_hits']} | {m['human_direct']} | {m['clean']} | "
                f"{m['wall_s']:.1f} | {m['sat_calls']:,} | {m['cuda_stream_s']:.1f} |"
            )
    lines.extend(
        [
            "",
            "Each credited surface required fresh native disagreement with CanDis v3.7 and SAT4J "
            "equivalence with polarity witnesses at scopes 3–5. Explicit cardinality on either endpoint "
            "also required 8/3, 8/4 and 16/4. Any refuted alias vetoes its input and normalized key. "
            f"The replay logged {s['incidents']} timeout recoveries and {len(s['borderline'])} borderline "
            "spellings. Unresolved claims earn no credit.",
            "",
            "## Paired estimates",
            "",
            "Pointwise 95% percentile intervals use 10,000 paired resamples of human parents with their "
            "variants, keeping all seeds and checkpoints together. They do not cover training variation.",
            "",
            "| Policy or contrast | Humans | Human pivots | Filtered | Pairs |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for label, m in s["estimates"].items():
        name = " minus ".join(NAMES[a] for a in label.split(" minus "))
        cells = [name]
        for field in ("human_hits", "human_direct", "clean", "pairs"):
            v = m[field]
            lo, hi = v["interval95"]
            cells.append(f"{v['mean']:.1f} [{lo:.1f}, {hi:.1f}]")
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "[Plan](design.json) · [Replay](audit/summary.json) · "
            "[Cost curves](audit/resource-curves.jsonl.gz) · [Strict novelty](../followup-controls/README.md)",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native", action="store_true")
    args = cli.parse_args()
    out = STUDY / "audit"
    if args.native:
        require(not out.exists() and not (STUDY / "SHA256SUMS").exists(), "Already audited")
        with TemporaryDirectory(dir=STUDY) as tmp:
            folder = Path(tmp) / "audit"
            folder.mkdir()
            result = compare(folder, True)
            seal(folder)
            folder.rename(out)
        (STUDY / "README.md").write_text(report(result))
        seal(STUDY)
    else:
        validate(STUDY)
        validate(out)
        result = compare(out, False)
        require((STUDY / "README.md").read_text() == report(result), "Changed SFT report")
    print("Verified joint audit of 15 fixed-budget runs", flush=True)


if __name__ == "__main__":
    main()
