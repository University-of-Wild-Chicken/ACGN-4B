"""Independent native replay of exact output spellings under the tag v3.7."""

import json
import os
import select
import subprocess
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

from audit_pivot32 import INPUTS, ROOT, file_hash, indexed, require, rows
from escape_families.cohort import emit_gzip
from escape_families.stress import stress_pair
from frontier_discoveries import (
    RewriteNormalizer,
    Verifier,
    checked_native,
    transfer_check,
    verify_build,
)

COMMIT = "f80b6012ba8082c8ec1c8f826276e78a35e8d434"
PIPELINE = "canonical-alloy-pipeline-v45-projected-support"
RELEASE = ROOT / ".deps/acgn-v3.7"
BUILD = ROOT / "build/v3.7"
CLASSES = BUILD / "verifier/classes"
NORMALIZER = BUILD / "normalizer"
SEMANTIC = BUILD / "semantic/classes"
STUDY = ROOT / "evidence/v3.7/full-menu-multiseed"


def schedule():
    return indexed(rows(INPUTS / "schedules/heldout.jsonl"), "input_key")


@contextmanager
def workers():
    verify_build(CLASSES, NORMALIZER, RELEASE)
    require(
        subprocess.check_output(
            ["git", "-C", str(RELEASE), "rev-parse", "HEAD"], text=True
        ).strip()
        == COMMIT,
        "Wrong CanDis release",
    )
    with ExitStack() as stack:
        scratch = stack.enter_context(tempfile.TemporaryDirectory())
        wider = transfer_check.Worker(transfer_check.build(scratch, RELEASE), 60)
        stack.callback(wider.close)
        normalizer = stack.enter_context(RewriteNormalizer(NORMALIZER, RELEASE))
        strict = stack.enter_context(Verifier(CLASSES, RELEASE, 60))
        yield normalizer, strict, wider


def score(normalizer, strict, wider, row, text):
    n = normalizer.normalize(row["context"], text)
    v = checked_native(strict, row, text, SEMANTIC)
    require(
        v["typed"] and v.get("candidate_ast_sha256") == n["ast_sha256"],
        "Normalizer and bounded worker parsed different terms",
    )
    require(
        v.get("pipeline") == PIPELINE or v.get("canonical_status") == "CANONICAL_ERROR",
        "Missing v3.7 pipeline identity",
    )
    return {
        "scope3": v,
        "scopes4_5": wider.check({**row, "candidate": text})["checks"],
        "normalized_candidate": n["normalized_sha256"],
        "unresolved": n.get("unresolved_obligations", []),
    }


def publish_rows(path, records):
    part = path.with_suffix(".partial")
    emit_gzip(part, records)
    part.replace(path)


@contextmanager
def term_worker(temp):
    """Invoke the existing EscapeTerms AST/stress protocol linked to this release."""
    source = ROOT / "scripts/escape_families/EscapeTerms.java"
    cp = os.pathsep.join([str(CLASSES), str(RELEASE / "lib/*")])
    subprocess.run(
        [
            "javac",
            "--release",
            "17",
            "-encoding",
            "UTF-8",
            "-proc:none",
            "-cp",
            cp,
            "-d",
            str(temp),
            str(source),
        ],
        check=True,
    )
    cmd = [
        "java",
        "-Xmx768m",
        "-XX:ActiveProcessorCount=2",
        "-Dorg.slf4j.simpleLogger.defaultLogLevel=error",
        "-cp",
        os.pathsep.join([str(temp), cp]),
        "explorer.EscapeTerms",
    ]
    proc = None

    def close():
        nonlocal proc
        if proc is not None:
            proc.kill()
            proc.wait()
            proc.stdin.close()
            proc.stdout.close()
            proc = None

    def request(deadline=None, **req):
        nonlocal proc
        if proc is None:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0
            )
        proc.stdin.write((json.dumps(req) + "\n").encode())
        timeout = deadline if deadline is not None else 60
        ready = select.select([proc.stdout], [], [], timeout)[0]
        line = proc.stdout.readline() if ready else None
        if not line:
            close()
            require("scope" in req, "Failed to parse registered surface")
            return {
                "status": "worker_failure" if ready else "timeout",
                "deadline_seconds": timeout,
                "scope": req["scope"],
                "bitwidth": req["bitwidth"],
            }
        reply = json.loads(line)
        require(reply.pop("id") == req["id"], "Out-of-order stress worker")
        return reply

    try:
        yield request
    finally:
        close()


def check_native(out, inputs, refs, surfaces):
    def bounded(work):
        for (k, text), info in sorted(surfaces.items()):
            p = score(*work, inputs[k], text)
            require(
                p["scope3"]["source_ast_sha256"] == refs[k]["source_ast"]
                and p["normalized_candidate"] == info["key"],
                "Independent native AST or normalization changed",
            )
            yield dict(input_key=k, candidate=text, claims=info["claims"], **p)

    with workers() as work:
        publish_rows(out / "bounded.jsonl.gz", bounded(work))

    def stressed(request):
        for r in rows(out / "bounded.jsonl.gz"):
            if not any(
                item["status"] == "verified"
                for items in r["claims"].values()
                for item in items
            ):
                continue
            k, n, text = r["input_key"], r["normalized_candidate"], r["candidate"]
            common = {
                "candidate": text,
                "context": inputs[k]["context"],
                "source": inputs[k]["source"],
            }
            ident = k + "/" + n
            ast = request(id=ident, **common)
            require(
                all(
                    ast[s]["sha256"] == r["scope3"][s + "_ast_sha256"]
                    for s in ("source", "candidate")
                ),
                "Independent parser disagrees",
            )
            trees = {s + "_tree": ast[s]["tree"] for s in ("source", "candidate")}
            yield dict(
                input_key=k,
                candidate=text,
                normalized_candidate=n,
                **trees,
                checks=stress_pair(
                    request, pair_id=ident, **common, **trees, include_closure=False
                ),
            )

    with tempfile.TemporaryDirectory() as tmp, term_worker(Path(tmp)) as request:
        publish_rows(out / "stress.jsonl.gz", stressed(request))


def manifest(out, files):
    return "".join(f"{file_hash(out / n)}  {n}\n" for n in files)


def check_or_write(out, files, native):
    data = manifest(out, files)
    if native:
        (out / "SHA256SUMS").write_text(data)
    else:
        require(
            (out / "SHA256SUMS").read_text() == data,
            "Audit archive differs from manifest",
        )
