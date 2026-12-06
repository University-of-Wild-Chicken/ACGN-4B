"""Join the two published cohorts and independently verified surfaces by original input."""

from contextlib import contextmanager
import select
import gzip
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from audit_pivot32 import (
    COMMIT,
    INPUTS,
    decision,
    file_hash,
    indexed,
    read,
    require,
    rows,
)
from pivot_attrition import sealed_support

EVIDENCE = ROOT / "evidence/v3.6/frontier"
PIVOTS = ROOT / "evidence/v3.6/pivot-search-32"


def collect():
    support = sealed_support(PIVOTS)
    schedule = indexed(rows(INPUTS / "schedules/heldout.jsonl"), "input_key")
    data = indexed(rows(INPUTS / "cohort/dataset/examples.jsonl"), "id")
    summary = read(EVIDENCE / "discovery-summary.json")
    refs = read(PIVOTS / "audit/references.json")
    proofs = EVIDENCE / "discovery-proof.jsonl.gz"
    require(
        file_hash(proofs) == summary["independent_proof_sha256"],
        "Independent proof ledger changed",
    )
    native = {(r["input_key"], r["candidate"]): r for r in rows(proofs)}
    draws = {}
    for arm in ("exclusive/symbolic-multi", "bm25-frontier"):
        path = EVIDENCE / arm / "draws.jsonl.gz"
        require(
            file_hash(path) == summary["draw_sha256"][arm.split("/")[-1]],
            "Changed search ledger",
        )
        draws[arm] = {
            (r["input_key"], r["normalized_candidate"]): r
            for r in rows(path)
            if r["discovery"]
        }
    selected = []
    for (key, norm), draw in sorted(draws["bm25-frontier"].items()):
        r = schedule[key]
        hybrid_only = (key, norm) not in draws["exclusive/symbolic-multi"]
        human = (
            r["origin"] == "alloy4fun"
            and draw["stage"] == "model"
            and norm not in support[key]
        )
        if not (hybrid_only or human):
            continue
        proof = native[key, draw["candidate"]]
        require(
            decision(proof, refs[key]) == "verified"
            and norm == proof["normalized_candidate"],
            "Missing native proof",
        )
        record = {
            k: r[k] for k in ("context", "source", "origin", "group", "input_key")
        }
        record.update(
            pair_id=key + "/" + norm,
            example_id=r["id"],
            human_parent=data[r["id"]].get("parent_id") or r["id"],
            candidate=draw["candidate"],
            stage=draw["stage"],
            slot=draw["ordinal"],
            parent_slot=draw["parent_slot"],
            parent_depth=draw["parent_depth"],
            parent_normalized=draw["parent_key"],
            hybrid_only=hybrid_only,
            outside_full_menu=norm not in support[key],
            human_neural_off_menu=human,
            normalized_candidate=norm,
            ast_digests=[
                proof["scope3"][side + "_ast_sha256"]
                for side in ("source", "candidate")
            ],
        )
        selected.append(record)
    require(
        len(selected) == 666
        and sum(r["hybrid_only"] for r in selected) == 663
        and sum(r["human_neural_off_menu"] for r in selected) == 63
        and len({r["input_key"] for r in selected if r["human_neural_off_menu"]}) == 45,
        "Wrong study cohort",
    )
    return selected


@contextmanager
def java_worker(directory):
    classes = ROOT / "build/verifier/classes"
    release = ROOT / ".deps/acgn-v3.6"
    require(
        subprocess.check_output(
            ["git", "-C", str(release), "rev-parse", "HEAD"], text=True
        ).strip()
        == COMMIT,
        "Wrong CanDis release",
    )
    source = Path(__file__).with_name("EscapeTerms.java")
    cp = f"{classes}:{release}/lib/*"
    subprocess.run(
        [
            "javac",
            "--release",
            "17",
            "-encoding",
            "UTF-8",
            "-proc:none",
            "-d",
            str(directory),
            "-cp",
            cp,
            str(source),
        ],
        check=True,
    )
    command = [
        "java",
        "-XX:ActiveProcessorCount=2",
        "-Xmx768m",
        "-Dorg.slf4j.simpleLogger.defaultLogLevel=error",
        "-cp",
        f"{directory}:{cp}",
        "explorer.EscapeTerms",
    ]
    worker = None

    def close(kill=False):
        nonlocal worker
        if worker is None:
            return
        if kill:
            worker.kill()
        worker.stdin.close()
        status = worker.wait()
        worker.stdout.close()
        worker = None
        if status and not kill:
            raise RuntimeError("Java worker failed")

    def request(deadline=None, **r):
        nonlocal worker
        if worker is None:
            worker = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
            )
        worker.stdin.write(json.dumps(r) + "\n")
        worker.stdin.flush()
        if (
            deadline is not None
            and not select.select([worker.stdout], [], [], deadline)[0]
        ):
            close(True)
            return dict(
                status="timeout",
                deadline_seconds=deadline,
                scope=r["scope"],
                bitwidth=r["bitwidth"],
            )
        line = worker.stdout.readline()
        if not line and deadline is not None:
            close(True)
            return dict(
                status="worker_failure", scope=r["scope"], bitwidth=r["bitwidth"]
            )
        a = json.loads(line)
        require(a.pop("id") == r["id"], "Out-of-order native worker")
        return a

    try:
        yield request
    finally:
        close()


def emit_gzip(path, records):
    with path.open("wb") as stream, gzip.GzipFile(
        filename="", fileobj=stream, mode="wb", mtime=0
    ) as out:
        for row in records:
            out.write(
                (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
            )


def attach_terms(selected, request):
    for r in selected:
        terms = request(
            id=r["pair_id"], **{k: r[k] for k in ("source", "candidate", "context")}
        )
        for side, digest in zip(("source", "candidate"), r["ast_digests"]):
            require(
                terms[side]["sha256"] == digest,
                f"Parsed {side} differs from independent verification",
            )
            r[side + "_tree"] = terms[side]["tree"]
