#!/usr/bin/env python3
"""Audit measured search ledgers and compare discoveries on equal slots or equal resource limits."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import json
import math
from hashlib import sha256
from pathlib import Path

from replicate import ROOT, digest, read
from rl.equality_explorer.discovery_audit import native_status
from rl.equality_explorer.open_novelty import classify

FRACTIONS = (0., .05, .1, .25, .5, .75, 1.)
CHECKPOINTS = (1, 4, 8, 16, 32)
RESOURCES = ("wall_s", "inclusive_wall_s", "sat_calls", "gpu_s", "inclusive_gpu_s", "reserved_gpu_s")
REF_PATH = ROOT / "evidence/v3.6/pivot-search-32/search/references.json"


def audit_batch_costs(draws, protocol, summary):
    """Check device-event charges and per-slot apportionment against the globally completed batches."""
    slots = protocol["model_slots"]
    startup_gpu = summary["startup_gpu_s"]
    startup_wall = summary["inclusive_startup_wall_s"]
    batch = 0
    remaining = 0
    generated = 0
    batch_s = gpu_s = wall_s = 0.
    last = None
    for row in draws:
        last = row
        stage = row["stage"]
        if (stage == "model") != (row["ordinal"] in slots):
            raise ValueError("Neural event outside its declared slot schedule")
        if stage == "model":
            g = row["generation"]
            if remaining == 0:
                batch += 1
                remaining = size = g["batch_size"]
                batch_slot = row["ordinal"]
                batch_s = g["batch_gpu_s"]
                if not (1 <= size <= protocol["batch_size"] and 0 < batch_s < float("inf")):
                    raise ValueError("Invalid CUDA event or batch size")
                gpu_s += batch_s
            if (g["decoder_batch"] != batch or row["ordinal"] != batch_slot or g["batch_size"] != size or
                    g["batch_gpu_s"] != batch_s or not math.isclose(row["gpu_s"] * size, batch_s) or
                    row["gpu_s"] != g["gpu_s"]):
                raise ValueError("A decoder batch or its cost shares changed before all members completed")
            remaining -= 1
            generated += 1
        elif remaining or row["gpu_s"] != 0:
            raise ValueError("Incomplete decoder group or device time charged to a symbolic draw")
        wall_s += row["wall_s"]
        checks = ((row["cumulative_gpu_s"], gpu_s), (row["inclusive_cumulative_gpu_s"], startup_gpu + gpu_s),
                  (row["inclusive_cumulative_wall_s"], startup_wall + row["cumulative_wall_s"]))
        if any(not math.isclose(x, y, abs_tol=1e-8) for x, y in checks):
            raise ValueError("An event's globally charged runtime disagrees with its observed clock or CUDA batch")
    expected_groups = math.ceil(summary["inputs"] / protocol["batch_size"]) * len(slots)
    if (not last or remaining or batch != expected_groups or generated != summary["inputs"] * len(slots) or
            not math.isclose(wall_s, last["cumulative_wall_s"], abs_tol=1e-8) or
            not math.isclose(wall_s, summary["actual_elapsed_wall_s"], abs_tol=1e-8) or
            not math.isclose(gpu_s, summary["gpu_s"], abs_tol=1e-8)):
        raise ValueError("Incomplete device groups or wall/CUDA charges missing at the endpoint")
    return dict(completed_decoder_batches=batch, neural_draws=generated, decoder_batch_gpu_s=gpu_s,
                apportioned_search_wall_s=wall_s, startup_gpu_s=startup_gpu, startup_wall_s=startup_wall)


def verify_sources(expected):
    """Resolve the instrumented implementation, including the retained first symbolic engine."""
    sources = {"frontier_search.py": ROOT / "scripts/frontier_search.py",
               "frontier_meter.py": ROOT / "scripts/frontier_meter.py",
               "SatCounter.java": ROOT / "scripts/instrumentation/SatCounter.java",
               "CounterProbe.java": ROOT / "scripts/instrumentation/CounterProbe.java"}
    actual = {name: digest(path) for name, path in sources.items()}
    engine = "frontier_search.py"
    historical = expected[engine]
    if actual[engine] != historical:
        if len(historical) != 64 or any(c not in "0123456789abcdef" for c in historical):
            raise ValueError("Invalid historical source digest")
        path = ROOT / "evidence/v3.6/frontier/source-snapshots" / (historical + ".py.gz")
        actual[engine] = sha256(gzip.decompress(path.read_bytes())).hexdigest()
    if actual != expected:
        raise ValueError("Measured runner or instrumentation differs from the supplied source")


def read_arm(directory, refs):
    summary = read(directory / "summary.json")
    protocol = read(directory / "protocol.json")
    path = directory / "draws.jsonl.gz"
    if not (summary["complete"] and summary["draws_sha256"] == digest(path)
            and summary["protocol_sha256"] == digest(directory / "protocol.json")
            and protocol["references_sha256"] == digest(REF_PATH)):
        raise ValueError(f"Incomplete or changed search ledger in {directory}")
    verify_sources(protocol["source_sha256"])
    arms = summary["arm"]
    neural = bool(protocol["model_slots"])
    allocation_offset = (protocol["model_metadata"]["gpu_allocation_start_offset_s"] if neural else None)
    if neural and not (math.isfinite(allocation_offset) and allocation_offset >= 0):
        raise ValueError("Missing or invalid device allocation origin")
    markers = {axis: [] for axis in RESOURCES}
    rows_by_budget = {k: Counter() for k in CHECKPOINTS}
    hits_at = {k: set() for k in CHECKPOINTS}
    points = []
    visited = defaultdict(set)
    certified = defaultdict(dict)
    next_slot = Counter()
    cumulative = Counter()
    gpu_attributed = 0.
    with gzip.open(path, "rt") as f:
        for row in map(json.loads, f):
            key, slot, stage = row["input_key"], row["ordinal"], row["stage"]
            if row["arm"] != arms or slot != next_slot[key] + 1 or slot > 32 or key not in refs:
                raise ValueError("Changed ledger order or cohort")
            next_slot[key] = slot
            target = row["normalized_candidate"]
            parent = row.get("parent_slot")
            if parent and (parent >= slot or certified[key].get(parent) != row["parent_key"]):
                raise ValueError("Unverified or future search parent")
            if stage == "exhausted":
                if target is not None or row["candidate"] is not None or row["discovery"]:
                    raise ValueError("Exhausted slot contains a proposal")
            else:
                identity = ("typed", target) if target is not None else ("untyped", row["candidate"].strip())
                if stage != "model" and identity in visited[key]:
                    raise ValueError("Symbolic sampler repeated an evaluated identity")
                if row["typed"] is True and ((identity not in visited[key]) != row["first_output"]):
                    raise ValueError("Incorrect normalized typed-repeat flag")
                visited[key].add(identity)
            if row["discovery"]:
                native = row["verification"]
                if (not target or target == refs[key]["source"] or target in refs[key]["teachers"] or
                        target in certified[key].values() or row.get("unresolved_normalization") or
                        not classify(native, 0.)["novelty_eligible"] or not native_status(row["scopes4_5"])):
                    raise ValueError("Discovery lacks original-relative verification or exclusion evidence")
                certified[key][slot] = target
            cumulative.update(sat_calls=row["sat_calls"], discoveries=int(row["discovery"]),
                              evaluated=int(stage != "exhausted"), inputs_started=int(slot == 1),
                              inputs_completed=int(slot == 32), slots=1,
                              inputs_hit=int(row["discovery"] and len(certified[key]) == 1))
            if cumulative["sat_calls"] != row["cumulative_sat_calls"]:
                raise ValueError("Cumulative SAT meter does not reconcile")
            gpu_attributed += row["gpu_s"]
            observed = dict(wall_s=row["cumulative_wall_s"], inclusive_wall_s=row["inclusive_cumulative_wall_s"],
                            gpu_s=row["cumulative_gpu_s"], inclusive_gpu_s=row["inclusive_cumulative_gpu_s"],
                            sat_calls=row["cumulative_sat_calls"],
                            reserved_gpu_s=row["inclusive_cumulative_wall_s"] - allocation_offset if neural else 0.)
            for axis, value in observed.items():
                if not math.isfinite(value) or value < 0 or (markers[axis] and value < markers[axis][-1]):
                    raise ValueError("Nonmonotone resource counter")
                markers[axis].append(value)
            points.append({k: cumulative[k] for k in ("slots", "evaluated", "discoveries", "inputs_started",
                                                       "inputs_completed", "inputs_hit")})
            for k in CHECKPOINTS:
                if slot <= k:
                    c = rows_by_budget[k]
                    c.update(slots=1, discoveries=int(row["discovery"]), typed=int(row["typed"] is True),
                             typed_repeats=int(row["typed"] is True and not row["first_output"]),
                             evaluated=int(stage != "exhausted"), exhausted=int(stage == "exhausted"),
                             sat_calls=row["sat_calls"], gpu_s=row["gpu_s"], wall_s=row["wall_s"])
                    if row["discovery"]:
                        hits_at[k].add(key)
    if (len(next_slot) != summary["inputs"] or set(next_slot.values()) != {32} or
            not math.isclose(gpu_attributed, markers["gpu_s"][-1], abs_tol=1e-8)):
        raise ValueError("Incomplete input coverage or GPU time attribution")
    for k, c in rows_by_budget.items():
        c["inputs_hit"] = len(hits_at[k])
        if any(not math.isclose(v, summary["hit_at"][str(k)][name], abs_tol=1e-8) for name, v in c.items()):
            raise ValueError(f"Equal-slot recount differs at {k} for {arms}")
    with gzip.open(path, "rt") as trace:
        summary["resource_audit"] = audit_batch_costs(map(json.loads, trace), protocol, summary)
    return protocol, summary, markers, points


def plot(arms, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    labels = {"symbolic-single": "One-hop mutation", "symbolic-multi": "Multi-hop mutation",
              "bm25-open": "BM25, original prompt", "bm25-frontier": "BM25, frontier prompt",
              "bm25-frontier-rloo": "RLOO + KL, BM25 frontier"}
    colors = ("#2563a7", "#cb6522", "#088267", "#8b4b94", "#5d5651")
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 5.6), constrained_layout=True, sharey=True)
    plot_axes = axes.ravel()
    resources = (("inclusive_wall_s", "Elapsed wall time (s)"),
                 ("sat_calls", "SAT4J solve calls"), ("inclusive_gpu_s", "CUDA-stream time (s)"))
    for i, (name, (summary, markers, points)) in enumerate(arms.items()):
        color = colors[i % len(colors)]
        style = ("-", "--", "-.", ":")[i % 4]
        label = labels.get(name, name)
        values = [summary["hit_at"][str(k)]["discoveries"] for k in CHECKPOINTS]
        plot_axes[0].plot(CHECKPOINTS, values, color=color, ls=style, marker="o", ms=3.2, label=label)
        for ax, (resource, _) in zip(plot_axes[1:], resources, strict=True):
            if resource == "inclusive_gpu_s" and markers[resource][-1] == 0:
                # Every symbolic discovery is already available under a zero device-time cap.
                horizon = max(m[resource][-1] for _, m, _ in arms.values())
                endpoint = points[-1]["discoveries"]
                ax.plot([0, horizon], [endpoint, endpoint], color=color, ls=style, lw=1.1)
                ax.scatter(0, endpoint, color=color, s=16, zorder=5, clip_on=False)
                continue
            x, y = [0.], [0]
            for limit, point in zip(markers[resource], points, strict=True):
                if point["discoveries"] != y[-1]:
                    x.append(limit)
                    y.append(point["discoveries"])
            x.append(markers[resource][-1])
            y.append(y[-1])
            ax.step(x, y, where="post", color=color, ls=style, lw=1.5)
            ax.scatter(x[-1], y[-1], color=color, s=16, zorder=5)
    plot_axes[0].set(xlabel="Draw slots per input", xticks=CHECKPOINTS)
    for ax, (resource, label) in zip(plot_axes[1:], resources, strict=True):
        ax.set_xlabel(label)
        if all(m[resource][-1] == 0 for _, m, _ in arms.values()):
            ax.set(xlim=(-.35, .35), xticks=[0])
        else:
            ax.set_xlim(left=0)
        ax.ticklabel_format(style="plain", axis="x", useOffset=False)
    for ax in (plot_axes[0], plot_axes[2]):
        ax.set_ylabel("Distinct verified rewrites")
    for ax in plot_axes:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.grid(axis="y", lw=.4, color="#c8c8c8")
        ax.spines[["top", "right"]].set_visible(False)
    plot_axes[0].legend(facecolor="white", edgecolor="none", framealpha=1, fontsize=8, loc="upper left")
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=180, metadata={"Software": "Matplotlib"})
    pdf_metadata = dict(Creator="Matplotlib", Producer="Matplotlib", Title="Verified search discoveries",
                        CreationDate=None, ModDate=None)
    fig.savefig(stem.with_suffix(".pdf"), metadata=pdf_metadata)
    plt.close(fig)


def compare(dirs, figure=None):
    refs = read(REF_PATH)
    arms = {}
    common = None
    for path in dirs:
        protocol, summary, markers, points = read_arm(path, refs)
        arm = summary["arm"]
        identity = tuple(protocol[k] for k in ("acgn", "schedule_sha256", "menu_sha256", "references_sha256",
                                                "cohort", "budget", "batch_size", "verifier_sha256", "normalizer_sha256", "source_sha256"))
        if arm in arms or (common and identity != common):
            raise ValueError("Duplicate arm or experiment cohorts/protocols differ")
        common = identity
        arms[arm] = (summary, markers, points)
    if figure is not None:
        plot(arms, figure)
    def at_limit(axis, budget):
        performance = {}
        for name, (_, markers, points) in arms.items():
            index = bisect_right(markers[axis], budget) - 1
            performance[name] = points[index] if index >= 0 else dict.fromkeys(points[0], 0)
        return dict(limit=budget, arms=performance)

    curves = {}
    for axis in RESOURCES:
        ends = [markers[axis][-1] for _, markers, _ in arms.values()]
        positive = [v for v in ends if v > 0]
        horizon = min(positive) if "gpu_s" in axis and positive else min(ends)
        curve = []
        for budget in sorted({int(horizon * f) if axis == "sat_calls" else horizon * f for f in FRACTIONS}):
            curve.append(at_limit(axis, budget))
        curves[axis] = dict(common_horizon=horizon, points=curve)
    multihop_caps = {}
    if "symbolic-multi" in arms:
        for axis in ("inclusive_wall_s", "sat_calls"):
            multihop_caps[axis] = at_limit(axis, arms["symbolic-multi"][1][axis][-1])
    return dict(complete=True, multihop_endpoint_caps=multihop_caps, cohort=common[4], budget=common[5],
                definition="Empirical right-continuous chronological curves; only completed slots count. Set identical caps at each fraction of smallest arm endpoint. On GPU axes, use smallest positive endpoint, with CPU-only endpoints reached at zero GPU-seconds. Other resources are unconstrained on each one-resource axis.",
                startup="Inclusive wall starts at the invocation timestamp supplied by the CLI. It includes validation, model load, JVM agent build/calibration and worker startup. Search-only wall starts before cold worker startup. GPU startup is included on the inclusive GPU axis. SAT axis counts search solves only, excluding meter self-tests. Reserved GPU is charged continuously from the recorded device allocation origin until each result, including solver and CPU waits; CPU-only arms reserve zero. CUDA-stream seconds time measured model operations and are reported separately.",
                equal_slots={name: summary["hit_at"] for name, (summary, _, _) in arms.items()},
                endpoints={name: {axis: markers[axis][-1] for axis in RESOURCES}
                           for name, (_, markers, _) in arms.items()},
                resource_audit={name: s["resource_audit"] for name, (s, _, _) in arms.items()},
                provenance={name: {k: s[k] for k in ("draws_sha256", "protocol_sha256")}
                            for name, (s, _, _) in arms.items()}, resource_curves=curves)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arms", type=Path, nargs="+")
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--figure", type=Path, help="Output stem for the full pointwise PDF and PNG curves")
    opts = cli.parse_args()
    data = compare(opts.arms, opts.figure)
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    opts.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
