"""Read-only CanDis canonical fingerprints for the typed, archived symbolic inventory."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
import re
import select
import subprocess
from tempfile import TemporaryDirectory
import threading
import time

from audit_pivot32 import ROOT, file_hash, indexed, read, require, rows, write
from frontier_meter import EXPORT, SOURCE, snapshot
from rl.equality_explorer.verifier_build import verify_build

BASE = ROOT / "evidence/v3.7"
CPU = BASE / "full-menu-multiseed"
GEN = BASE / "expanded-control"
SUPPORT = BASE / "expanded-support"
HARD = BASE / "hard-residual/audit"
SFT = BASE / "sft-only/audit"
OUT = BASE / "expanded-forms"
BUILD = ROOT / "build/v3.7"
CLASSES = BUILD / "verifier/classes"
RELEASE = ROOT / ".deps/acgn-v3.7"
DRIVER = Path(__file__).resolve()
JAVA = DRIVER.with_name("ExpandedForms.java")
COMMIT = "f80b6012ba8082c8ec1c8f826276e78a35e8d434"
PIPELINE = "canonical-alloy-pipeline-v45-projected-support"
PINS = {
    CPU: "b4a1672219a1f7c295a0bd20212c5ac20b4222a325f85dcac305b8d8025b69d6",
    GEN: "ae0f63ee8668e01faf1cf020fed56c88a3cd5a70f90b57feb0724c454e1913a4",
    SUPPORT: "e43453ffbb4fb6e782a3c9e0bbfe833458672375274865678be111b656e6aec2",
    HARD: "21622eda0e1b1b6fefc2b2fef9921985a467df708d7ac2b60270b2f7028d05a8",
}
DIGEST = re.compile(r"[a-f0-9]{64}")
IDENTITY = ("candidate_ast_sha256", "source_ast_sha256", "candidate_canonical", "source_canonical")
TIMEOUT = 60
WALL_LIMIT = 8700


def validate(folder, pin=None):
    manifest = folder / "SHA256SUMS"
    if pin:
        require(file_hash(manifest) == pin, f"Manifest mismatch {folder}")
    for line in manifest.read_text().splitlines():
        h, name = line.split("  ", 1)
        require(file_hash(folder / name) == h, f"Changed {folder/name}")


def seal(folder):
    files = sorted(p for p in folder.iterdir() if p.name != "SHA256SUMS")
    require(all(p.is_file() and not p.name.endswith(".partial") for p in files), "Incomplete output")
    (folder / "SHA256SUMS").write_text("".join(f"{file_hash(p)}  {p.name}\n" for p in files))
    validate(folder)


def publish(path, data):
    part = path.with_suffix(".partial")
    with part.open("wb") as stream, gzip.GzipFile(
        fileobj=stream, filename="", mode="wb", mtime=0, compresslevel=4
    ) as ledger:
        for row in data:
            ledger.write((json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n").encode())
    part.replace(path)


def insert(group, text, norm, ast, origin):
    require(isinstance(text, str) and (norm is None or DIGEST.fullmatch(norm)), "Bad candidate")
    prev = group.setdefault(text, [norm, ast, 0])
    require(prev[0] == norm and (prev[1] is None or ast is None or prev[1] == ast), "Shared surface changed")
    prev[1] = prev[1] or ast
    prev[2] |= origin


def inventory():
    """The set is the exact union of spellings. Never deduplicate by normalized key or AST."""
    inputs = indexed(rows(ROOT / "replication/inputs/schedules/heldout.jsonl.gz"), "input_key")
    allocation = indexed(read(CPU / "handoff.json")["allocation"], "input_key")
    refs = read(CPU / "menus/references.json")
    require(len(allocation) == 409 and set(allocation) <= inputs.keys(), "Wrong cohort")
    jobs = {}
    for row in rows(SUPPORT / "surfaces.jsonl.gz"):
        k = row["input_key"]
        require(k in allocation and k not in jobs, "Bad support key")
        jobs[k] = {}
        for text, item in row["surfaces"].items():
            insert(jobs[k], text, item["normalized_candidate"], item.get("ast"), 1)
    require(jobs.keys() == allocation.keys(), "Missing support input")
    for d in rows(GEN / "generated.jsonl.gz"):
        insert(
            jobs[d["input_key"]], d["candidate"], d["normalized_candidate"], d.get("candidate_ast_sha256"), 2
        )
    menu = set()
    for r in rows(CPU / "menus/menus.jsonl.gz"):
        k = r["input_key"]
        if k not in jobs:
            continue
        require(k not in menu and set(r["raw"]) == r["keys"].keys(), "Missing raw menu")
        menu.add(k)
        for text, n in r["keys"].items():
            insert(jobs[k], text, n, None, 4)
    require(menu == jobs.keys(), "Missing menu input")
    selected = {}
    totals = Counter()
    for k, g in jobs.items():
        r = inputs[k]
        require(r["id"] == allocation[k]["id"], "Source drift")
        selected[k] = dict(
            id=r["id"],
            input_key=k,
            origin=r["origin"],
            context=r["context"],
            source=r["source"],
            source_ast=refs[k]["source_ast"],
        )
        typed = {t: v for t, v in g.items() if v[0] is not None}
        totals.update(typed=len(typed), untyped=len(g) - len(typed), inputs=1)
        jobs[k] = typed
    return selected, jobs, dict(totals)


def registration(jobs, counts):
    files = (
        JAVA,
        DRIVER,
        ROOT / "scripts/frontier_meter.py",
        SOURCE / "SatCounter.java",
        ROOT / "rl/equality_explorer/EqualityVerifier.java",
        ROOT / "rl/equality_explorer/FormulaShape.java",
        ROOT / "replication/inputs/schedules/heldout.jsonl.gz",
        CLASSES.parent / "build.json",
    )
    return dict(
        commit=COMMIT,
        pipeline=PIPELINE,
        source_sha256={str(f.relative_to(ROOT)): file_hash(f) for f in files},
        archives={str(d.relative_to(ROOT)): h for d, h in PINS.items()},
        counts=counts,
        workers=jobs,
        model=None,
        adapter_sha256=None,
        max_worker_heap_mib=768,
        deadline_s=TIMEOUT,
        wall_limit_s=WALL_LIMIT,
        selection="All original raw menu, two-hop support and generated queue spellings with a recorded "
        "non-null normalized key, separately by input and exact spelling, including unresolved "
        "removals and unattempted tails. No new proposal, decision or equivalence claim.",
        provenance_bits={
            "1": "expanded-support",
            "2": "expanded-control/generated",
            "4": "original raw menu",
        },
        method="Same synthetic module, profile, MASG, both prepare calls and digest() as EqualityVerifier. "
        "Skip its identity gates to include all typed spellings. No command comparison, solver or Rewarder. "
        "Observe SAT4J and Alloy command entry points without calibration solves.",
        exclusion="Any failed spelling or inconsistent identity invalidates all canonical novelty credit "
        "on its input. Digest differences do not imply semantic inequivalence.",
        validation="Independently compare both ASTs and canonical digests with the expanded-control native "
        "audit and all shared spellings in hard-residual/audit. Compare the SFT replay when available.",
    )


def build(temp):
    classes = temp / "classes"
    classes.mkdir()
    cp = os.pathsep.join((str(CLASSES), str(RELEASE / "lib/*")))
    subprocess.run(
        [
            "javac",
            "--release",
            "17",
            "-proc:none",
            "-encoding",
            "UTF-8",
            "-cp",
            cp,
            "-d",
            str(classes),
            str(JAVA),
        ],
        check=True,
    )
    agent = temp / "instrumentation"
    agent.mkdir()
    subprocess.run(
        ["javac", "--add-exports", EXPORT, "-proc:none", "-d", str(agent), str(SOURCE / "SatCounter.java")],
        check=True,
    )
    jar, manifest = temp / "meter.jar", temp / "MANIFEST.MF"
    manifest.write_text("Manifest-Version: 1.0\nPremain-Class: frontier.SatCounter\n\n")
    subprocess.run(
        ["jar", "--create", "--file", str(jar), "--manifest", str(manifest), "-C", str(agent), "."],
        check=True,
    )
    counters = temp / "counters"
    counters.mkdir()
    cmd = [
        "nice",
        "-n",
        "15",
        "java",
        "-Xmx768m",
        "-XX:ActiveProcessorCount=1",
        "-Dorg.slf4j.simpleLogger.defaultLogLevel=error",
        f"--add-exports={EXPORT}",
        f"-javaagent:{jar}={counters}",
        "-cp",
        os.pathsep.join((str(classes), cp)),
        "explorer.ExpandedForms",
    ]
    return cmd, counters


class Worker:
    def __init__(self, cmd):
        self.cmd = cmd
        self.proc = None
        self.sequence = 0

    def close(self):
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
            self.proc.stdin.close()
            self.proc.stdout.close()
            self.proc = None

    def request(self, r, text):
        self.sequence += 1
        if self.proc is None:
            self.proc = subprocess.Popen(
                self.cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd=RELEASE,
                bufsize=0,
            )
        p = self.proc
        try:
            query = dict(id=self.sequence, context=r["context"], source=r["source"], candidate=text)
            p.stdin.write((json.dumps(query) + "\n").encode())
            if not select.select([p.stdout], [], [], TIMEOUT)[0]:
                self.close()
                return dict(status="TIMEOUT")
            answer = json.loads(p.stdout.readline())
            if answer.pop("id") != self.sequence:
                raise ValueError("Wrong request id")
            return answer
        except (OSError, ValueError, KeyError) as e:
            self.close()
            return dict(status="WORKER_ERROR", detail=str(e)[:256])


def classify(r, text, expected, reply):
    n, ast, origin = expected
    item = dict(input_key=r["input_key"], candidate=text, normalized_candidate=n, provenance=origin, **reply)
    if reply["status"] == "OK":
        if (
            reply["pipeline"] != PIPELINE
            or not all(DIGEST.fullmatch(reply[f]) for f in IDENTITY)
            or reply["source_ast_sha256"] != r["source_ast"]
            or (ast and reply["candidate_ast_sha256"] != ast)
        ):
            item["status"] = "IDENTITY_MISMATCH"
    return item


def all_forms(r, records):
    keys, sources, failures = set(), set(), []
    for d in records:
        if d["status"] != "OK":
            failures.append(dict(candidate=d["candidate"], status=d["status"]))
        else:
            keys.add(d["candidate_canonical"])
            sources.add(d["source_canonical"])
    if len(sources) > 1:
        failures.append(dict(status="MULTIPLE_SOURCE_FORMS"))
    return dict(
        input_key=r["input_key"],
        id=r["id"],
        origin=r["origin"],
        complete=not failures,
        typed_spellings=len(records),
        canonical_keys=sorted(keys),
        source_keys=sorted(sources),
        failures=failures,
    )


def run(out, inputs, groups, jobs):
    start = time.monotonic()
    curves, forms, workers = [], {}, []
    done = 0
    local = threading.local()
    with TemporaryDirectory() as tmp:
        temp = Path(tmp)
        cmd, counters = build(temp)
        write(
            out / "build.json",
            dict(
                java=subprocess.check_output(
                    ["java", "-version"], stderr=subprocess.STDOUT, text=True
                ).strip(),
                classes={str(p.relative_to(temp)): file_hash(p) for p in temp.rglob("*.class")},
            ),
        )

        def task(k):
            if not hasattr(local, "worker"):
                local.worker = Worker(cmd)
                workers.append(local.worker)
            r = inputs[k]
            records = []
            for text, target in sorted(groups[k].items()):
                answer = (
                    local.worker.request(r, text)
                    if time.monotonic() - start < WALL_LIMIT
                    else dict(status="WALL_LIMIT")
                )
                records.append(classify(r, text, target, answer))
            return k, records

        def results():
            nonlocal done
            work = sorted(inputs, key=lambda k: (-len(groups[k]), k))
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                futures = [pool.submit(task, k) for k in work]
                for future in as_completed(futures):
                    k, records = future.result()
                    forms[k] = all_forms(inputs[k], records)
                    done += len(records)
                    for d in records:
                        yield d
                    measured = snapshot(counters)
                    require(not any(measured.values()), "CanDis preparation unexpectedly invoked SAT")
                    wall = time.monotonic() - start
                    curves.append(
                        dict(
                            inputs=len(forms),
                            input_key=k,
                            spellings=done,
                            wall_s=wall,
                            cuda_stream_s=0,
                            **measured,
                        )
                    )
                    if len(forms) <= 3 or len(forms) % 10 == 0 or len(forms) == len(inputs):
                        print(
                            f"{len(forms)}/{len(inputs)} inputs, {done} typed spellings, "
                            f"{sum(not x['complete'] for x in forms.values())} incomplete, {wall:.1f}s",
                            flush=True,
                        )
                    # Release completed records without retaining every Future.
                    futures.remove(future)

        try:
            publish(out / "spellings.jsonl.gz", results())
        finally:
            for worker in workers:
                worker.close()
        require(
            any(counters.glob("*.bin")) and not any(snapshot(counters).values()),
            "Missing or nonzero SAT meter",
        )
    publish(out / "forms.jsonl.gz", (forms[k] for k in sorted(forms)))
    write(out / "resource-curves.json", curves)


def compare_audit(out, audit):
    """Compare by exact spelling under the original input. A normalized key is insufficient."""
    if (audit / "bounded.jsonl.gz").is_file():
        paths = [audit / "bounded.jsonl.gz"]
        expanded = False
    else:
        paths = sorted(audit.glob("shards/*/audit/bounded.jsonl.gz"))
        expanded = True
    require(paths, "Missing native replay")
    validate(audit)
    targets = {}
    unavailable = Counter()
    for path in paths:
        for d in rows(path):
            v = d["scope3"]
            if not v.get("accepted"):
                continue
            pair = d["input_key"], d["candidate"]
            require(pair not in targets, "Ambiguous native record")
            if v.get("canonical_status") == "CANONICAL_ERROR":
                require(
                    v["pinned_candis_error"]["status"] == "CANONICAL_ERROR"
                    and not v.get("candidate_canonical"),
                    "Unexpected failed reference",
                )
                unavailable[pair[0]] += 1
            else:
                require(v["pipeline"] == PIPELINE, "Unexpected native pipeline")
            targets[pair] = d
    count = len(targets)
    failures = []
    matched = Counter()
    for item in rows(out / "spellings.jsonl.gz"):
        other = targets.pop((item["input_key"], item["candidate"]), None)
        if other is None:
            continue
        tag = (
            "matched"
            if item["status"] == "OK"
            and other["scope3"].get("pipeline") == PIPELINE
            and all(item[k] == other["scope3"][k] for k in IDENTITY)
            and (item["normalized_candidate"] == other["normalized_candidate"])
            else "mismatch"
        )
        if tag != "matched":
            failures.append(
                dict(input_key=item["input_key"], candidate=item["candidate"], status=item["status"])
            )
        matched[tag] += 1
        for arm in {a.split("/")[-1] for a in other["claims"]}:
            matched[f"{tag}_{arm}"] += 1
    require(not expanded or not targets, "Uncovered expanded-control acceptance")
    return dict(
        accepted=count,
        shared=count - len(targets),
        missing_reference_by_input=dict(unavailable),
        **matched,
        failures=failures,
        manifest_sha256=file_hash(audit / "SHA256SUMS"),
    )


def recount(out, inputs, groups):
    expected = indexed(rows(out / "forms.jsonl.gz"), "input_key")
    require(expected.keys() == inputs.keys(), "Missing canonical cohorts")
    counters = Counter()
    curves = read(out / "resource-curves.json")
    stream = iter(rows(out / "spellings.jsonl.gz"))
    todo = set(inputs)
    for i, cost in enumerate(curves, 1):
        k = cost["input_key"]
        todo.remove(k)
        data = []
        for text, item in sorted(groups[k].items()):
            d = next(stream)
            require(
                k == d["input_key"]
                and text == d["candidate"]
                and item[0] == d["normalized_candidate"]
                and item[2] == d["provenance"],
                "Missing or mismatched exact spelling",
            )
            if d["status"] == "OK":
                require(
                    d["pipeline"] == PIPELINE
                    and all(DIGEST.fullmatch(d[f]) for f in IDENTITY)
                    and inputs[k]["source_ast"] == d["source_ast_sha256"]
                    and (item[1] is None or item[1] == d["candidate_ast_sha256"]),
                    "Changed AST",
                )
            data.append(d)
            counters["spellings"] += 1
            counters[d["status"]] += 1
        summary = all_forms(inputs[k], data)
        require(summary == expected[k], "Canonical summary differs from its evidence")
        counters["forms"] += len(summary["canonical_keys"])
        counters["multiple_forms"] += len(summary["source_keys"]) > 1
        require(
            cost["inputs"] == i
            and cost["spellings"] == counters["spellings"]
            and cost["cuda_stream_s"] == cost["sat_calls"] == cost["alloy_commands"] == 0,
            "Bad cost curve",
        )
    require(not todo and next(stream, None) is None, "Unexpected canonical records")
    return dict(
        inputs=len(expected),
        incomplete=sorted(k for k, d in expected.items() if not d["complete"]),
        **counters,
        wall_s=curves[-1]["wall_s"],
        sat_calls=0,
        cuda_stream_s=0,
    )


def check_extraction(out, design):
    """Bind both the measured extraction code and the corrected audit reader."""
    incident = out / "incident.json"
    if incident.exists():
        for name, sha in read(incident)["completed_before_validation"].items():
            require(file_hash(out / name) == sha, f"Changed pre-validation receipt: {name}")
        original = out / "extraction-driver.py.txt"
        boundary = b"def compare_audit("
        require(
            original.read_bytes().split(boundary)[0] == DRIVER.read_bytes().split(boundary)[0],
            "Changed native extractor",
        )
        design["source_sha256"][str(DRIVER.relative_to(ROOT))] = file_hash(original)
    require(read(out / "design.json") == design, "Changed registration")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--native", action="store_true")
    mode.add_argument("--finalize", action="store_true", help="Offline validation of a complete extraction")
    cli.add_argument("--jobs", type=int, default=3, choices=(1, 2, 3))
    mode.add_argument("--check-audit", type=Path)
    args = cli.parse_args()
    out = args.out.resolve()
    if args.check_audit:
        validate(out)
        print(json.dumps(compare_audit(out, args.check_audit), sort_keys=True))
        return
    publish_analysis = args.native or args.finalize
    if args.finalize:
        require(not (out / "SHA256SUMS").exists(), "Already sealed")
    if not publish_analysis:
        validate(out)
    for folder, h in PINS.items():
        validate(folder, h)
    build_info = verify_build(CLASSES, BUILD / "normalizer", RELEASE)
    require(build_info["build"]["acgn"]["commit"] == COMMIT, "Different frozen build")
    inputs, groups, counts = inventory()
    design = registration(args.jobs if args.native else read(out / "design.json")["workers"], counts)
    if args.native:
        out.mkdir(parents=True, exist_ok=False)
        write(out / "design.json", design)
        print(json.dumps(counts), flush=True)
        run(out, inputs, groups, args.jobs)
    else:
        check_extraction(out, design)
    summary = recount(out, inputs, groups)
    audits = {"expanded": GEN, "hard": HARD}
    if (SFT / "SHA256SUMS").exists() if publish_analysis else "sft" in read(out / "validation.json"):
        audits["sft"] = SFT
    checks = {s: compare_audit(out, folder) for s, folder in audits.items()}
    require(
        not any(x["status"] == "OK" for a in checks.values() for x in a["failures"]),
        "Different canonical digest on a shared successful spelling",
    )
    summary["audit_reader_sha256"] = file_hash(DRIVER)
    if publish_analysis:
        write(out / "summary.json", summary)
        write(out / "validation.json", checks)
        (out / "README.md").write_text(
            """# Canonical duplicate sensitivity

The unit is an exact typed spelling on one original residual input.
All recorded source expansions, their conservative two-hop proposal set,
materialized queue tails and the uncapped original menus are included.
We retain distinct spellings even where their bounded novelty keys coincide.

Read forms.jsonl.gz by input_key. Exclude inputs where complete is false.
On the others, canonical_keys is the union of the candidate digests for that
input. Use it in addition to normalized membership, never as an equivalence
test. The spelling ledger includes the two AST hashes and two canonical
digests. Source consistency is checked across candidates. The provenance
bit mask records support (1), generated (2) and raw menu (4).

The dedicated Java reader prepares the same two-predicate module, semantic
profile and MASG as the frozen equality verifier. It does not apply identity
or novelty gates, run commands, invoke Rewarder or compare command rules.
The Java meter observes solver and command entries without issuing a probe.
Wall time spans helper compilation through ledger creation. No GPU is used.

Run `PYTHONPATH=.:scripts python scripts/v37_expanded_forms.py` to recount.
For fresh extraction add `--native --out build/fresh-canonical`. The worker
limit is three, each with 768 MiB maximum heap and OS nice increment 15.
To compare a subsequently sealed SFT audit without changing these files, use
`--check-audit evidence/v3.7/sft-only/audit`. Validation is by exact surface
and input with independent parser and native canonical receipts.
Replay rows that lack canonical digests due to pinned CanDis errors are
listed separately by input. They cannot count as matches. The extraction
driver, if archived after an interrupted validation, must match the design
hash and remain identical through the complete native extraction stage.
The reader hash in summary.json identifies the offline validation code.
"""
        )
        seal(out)
    else:
        require(
            read(out / "summary.json") == summary and read(out / "validation.json") == checks,
            "Changed totals",
        )
    print(json.dumps(dict(summary=summary, validation=checks), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
