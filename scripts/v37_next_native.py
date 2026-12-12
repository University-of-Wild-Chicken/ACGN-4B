"""Requalify the exact surfaces in both v3.7 archives without modifying either one."""
import argparse
import time
from collections import Counter
from pathlib import Path

from audit_pivot32 import file_hash, read, require, rows, write
from fullmenu406_verify import check_proof
from v37_audit_native import COMMIT, PIPELINE, ROOT, STUDY, check_native, publish_rows, schedule
from v37_costs import measured_run

OUT = STUDY.parent / "next-native-audit"
PINS = {STUDY: "b4a1672219a1f7c295a0bd20212c5ac20b4222a325f85dcac305b8d8025b69d6",
        STUDY.parent / "trained-multiseed": "8489f22fb89968ddbbdf1daa3530e6fea9396de62fce6f3c4a2b746eae834bdc"}
PASS = {"outside_selection", "passed_all_stress_bounds"}


def validate(folder, expected=None):
    manifest = folder / "SHA256SUMS"
    if expected:
        require(file_hash(manifest) == expected, f"Manifest mismatch {folder}")
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(file_hash(folder/name) == digest, f"Changed file {folder/name}")


def seal(folder):
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p != folder/"SHA256SUMS")
    require(not any(p.suffix in {".partial", ".tmp"} for p in files), "Unfinished study")
    (folder/"SHA256SUMS").write_text("".join(f"{file_hash(p)}  {p.relative_to(folder)}\n" for p in files))
    validate(folder)


def pool(statuses):
    statuses = set(statuses)
    require(statuses and statuses <= (PASS | {"counterexample", "inconclusive"}), "Unknown outcome")
    return next(s for s in ("counterexample", "inconclusive", "passed_all_stress_bounds", "outside_selection")
                if s in statuses)


def collect(inputs):
    pairs, surfaces, runs = {}, {}, {}
    for directory, expected in PINS.items():
        validate(directory, expected)
        for r in rows(directory/"audit/pairs.jsonl.gz"):
            k, n = r["input_key"], r["normalized_candidate"]
            require(r["origin"] == inputs[k]["origin"] and r["id"] == inputs[k]["id"], "Cohort drift")
            item = pairs.setdefault((k,n), dict(input_key=k, normalized_candidate=n, origin=r["origin"],
                                                id=r["id"], arms={}, archived={}))
            item["archived"][directory.name] = r["pooled_stress"]
            for arm, trace in r["arms"].items():
                label = directory.name+"/"+arm
                seed, name = arm.split("/")
                runs[label] = directory / ("seed-"+seed) / name
                require(label not in item["arms"], "Repeated normalized credit")
                item["arms"][label] = trace
                info = surfaces.setdefault((k,trace["candidate"]), dict(key=n,claims={}))
                require(info["key"] == n, "Conflicting normalizations")
                info["claims"][label] = [dict(slot=trace["slot"], status="verified")]
    require(len(runs) == 12, "Missing arm")
    return pairs, surfaces, runs


def main(native):
    inputs = schedule()
    refs = read(STUDY/"menus/references.json")
    pairs, surfaces, runs = collect(inputs)
    design = dict(commit=COMMIT, pipeline=PIPELINE, archives={d.name:v for d,v in PINS.items()},
                  inputs="all credited spellings including pre-stress rejects, exact original endpoints",
                  selection="Strict v45 plus SAT4J 3/3, 4/4, 5/4. AST # in either endpoint also requires 8/3,8/4,16/4. Any refutation or unresolved verdict vetoes normalized pair.",
                  membership="First credited surface by arm. Direct if any such record has model stage.",
                  adapters={label:read(d/"protocol.json")["model_metadata"]["adapter_sha256"] for label,d in runs.items()},
                  source={p.name:file_hash(p) for p in [Path(__file__),ROOT/"scripts/v37_audit_native.py",ROOT/"scripts/fullmenu406_verify.py"]})
    if native:
        OUT.mkdir(exist_ok=True)
        require(not (OUT/"SHA256SUMS").exists(), "Already sealed")
        write(OUT/"design.json",design)
        print(f"Checking {len(surfaces)} surfaces of {len(pairs)} normalized pairs",flush=True)
        start = time.monotonic()
        check_native(OUT, inputs, refs, surfaces)
        write(OUT/"timing.json",dict(replay_wall_s=time.monotonic()-start,cuda_s=0))
    else:
        validate(OUT)
        require(read(OUT/"design.json")==design, "Registration changed")
    checked, border = check_proof(OUT,inputs,refs,surfaces)
    require(not border, "Unexpected borderline")
    for (k,n), r in pairs.items():
        r["pooled_stress"] = pool(checked[k,a["candidate"]]["outcome"] for a in r["arms"].values())
        require(r["pooled_stress"] == pool(r["archived"].values()), "Changed verdict")
    accepted = {k:r for k,r in pairs.items() if r["pooled_stress"] in PASS}
    direct = {k:r for k,r in accepted.items() if any(a["stage"]=="model" for a in r["arms"].values())}
    human = {r["input_key"]:r for r in read(STUDY/"handoff.json")["allocation"] if r["origin"]=="alloy4fun"}
    misses = [human[k] for k in sorted(human.keys()-{k for k,n in accepted})]
    summary = dict(surface_checks=len(checked),surface_status=Counter(c["outcome"] for c in checked.values()),
                   pooled=Counter(r["pooled_stress"] for r in pairs.values()),survivors=len(accepted),
                   neural=len(direct),human_neural=sum(k in human for k,n in direct),
                   human_reached=len(human)-len(misses),human_unreached=len(misses),
                   search_seed_support=Counter(str(len({l.split("/")[1] for l in r["arms"]})) for r in accepted.values()),
                   run_support=Counter(str(len(r["arms"])) for r in accepted.values()))
    print(summary, flush=True)
    require((len(accepted),len(direct),summary["human_neural"],len(human),len(misses))==(1416,311,181,217,146),
            "Baseline reconciliation required")
    if native:
        publish_rows(OUT/"pairs.jsonl.gz",[pairs[k] for k in sorted(pairs)])
        write(OUT/"summary.json",summary)
        write(OUT/"unreached-human.json",misses)
        curves = {}
        for label, d in runs.items():
            path, cost = measured_run(d,{k:r["origin"] for k,r in accepted.items() if label in r["arms"]})
            curves[label]=dict(events=path, total=cost)
        publish_rows(OUT/"resource-curves.jsonl.gz",[dict(label=l,**v) for l,v in curves.items()])
        (OUT/"README.md").write_text("""# Cross-archive adjudication

Run `PYTHONPATH=.:scripts python scripts/v37_next_native.py` for an offline recount.
Use `--native` only in a clean output directory with the pinned v3.7 build.
The curves give the original online discovery events by slot, wall, SAT and GPU cost.
Each event reports cumulative surviving pairs, inputs and human inputs. Separate timing covers the fresh CPU replay.
Search-seed support counts distinct seed numbers across adapters. Run support counts arm and seed combinations.
Only keys with outside_selection or passed_all_stress_bounds are eligible. Bounded survival alone does not prove a law.
""")
        seal(OUT)
    else:
        require(read(OUT/"summary.json")==summary and read(OUT/"unreached-human.json")==misses and
                list(rows(OUT/"pairs.jsonl.gz"))==[pairs[k] for k in sorted(pairs)],"Recount changed")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native",action="store_true")
    main(cli.parse_args().native)
