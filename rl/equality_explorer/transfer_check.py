"""Independently recheck accepted JSONL pairs using only Alloy SAT at scopes 4 and 5, bitwidth 4.

    python -m equality_explorer.transfer_check CANDIS_SOURCE_ROOT < pairs.jsonl > transfer.jsonl

One JSON record per input (id, context, source, candidate). Each scope has its own wall-clock deadline. A timed-out JVM is killed and replaced. A counterexample refutes that candidate in its masked context.
"""
import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile


def build(classes, source_root):
    libs = Path(source_root).resolve() / "lib"
    java_source = Path(__file__).with_name("TransferCheck.java")
    subprocess.run(["javac", "--release", "17", "-encoding", "UTF-8", "-proc:none", "-cp",
                    str(libs / "*"), "-d", str(classes), str(java_source)], check=True)
    return ["java", "-Xmx768m", "-XX:ActiveProcessorCount=2", "-Dorg.slf4j.simpleLogger.defaultLogLevel=error",
            "-cp", os.pathsep.join([str(classes), str(libs / "*")]), "explorer.transfer.TransferCheck"]


class Worker:
    def __init__(self, cmd, timeout):
        self.cmd, self.timeout = cmd, timeout
        self.process = None

    def close(self):
        if self.process is not None:
            self.process.kill()
            self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()
            self.process = None

    def one(self, request):
        if self.process is None:
            self.process = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=subprocess.DEVNULL, bufsize=0)
        fallback = {"scope": request["scope"], "bitwidth": 4}
        try:
            self.process.stdin.write((json.dumps(request) + "\n").encode())
            if not select.select([self.process.stdout], [], [], self.timeout)[0]:
                self.close()
                return dict(fallback, status="TIMEOUT")
            result = json.loads(self.process.stdout.readline())
            if result.pop("id") != request["id"] or result["scope"] != request["scope"]:
                raise ValueError("Mismatched transfer reply")
            return result
        except (OSError, ValueError, KeyError) as error:
            self.close()
            return dict(fallback, status="ERROR", detail=str(error)[:500])

    def check(self, row):
        req = {key: row[key] for key in ("id", "context", "source", "candidate")}
        return {"id": req["id"], "checks": [self.one(dict(req, scope=s)) for s in (4, 5)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("--timeout", type=float, default=30, help="wall time in seconds per scope")
    parser.add_argument("--work-dir", type=Path, help="parent for temporary Java classes")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    with tempfile.TemporaryDirectory(dir=args.work_dir, prefix="eqx-transfer-") as classes:
        cmd = build(classes, args.source_root)
        worker = Worker(cmd, args.timeout)
        try:
            for line in sys.stdin:
                if line.strip():
                    print(json.dumps(worker.check(json.loads(line))), flush=True)
        finally:
            worker.close()


if __name__ == "__main__":
    main()
