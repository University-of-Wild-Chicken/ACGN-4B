"""Content-addressed interface to the bounded novelty-key worker."""
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import select
import subprocess


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


class RewriteNormalizer:
    def __init__(self, directory, source_root, timeout=60):
        self.directory = Path(directory).resolve()
        self.source_root = Path(source_root).resolve()
        self.timeout = timeout
        manifest = json.loads((self.directory / "build.json").read_text())
        if not manifest["complete"] or file_hash(Path(__file__)) != manifest["code_sha256"]["rewrite_normalizer.py"]:
            raise ValueError("Normalizer wrapper or manifest changed")
        actual_classes = {p.relative_to(self.directory).as_posix():file_hash(p) for p in (self.directory/"classes").rglob("*.class")}
        if manifest["classes_sha256"] != actual_classes:
            raise ValueError("Normalizer classes changed")
        jar_dir = self.source_root/"lib"
        jars = {p.name:file_hash(p) for p in jar_dir.glob("*.jar")}
        if manifest["jars_sha256"] != jars:
            raise ValueError("Normalizer libraries changed")
        self.sequence = 0
        self.process = None
        self.normalize = lru_cache(maxsize=8192)(self._normalize)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.process is not None:
            self.process.kill()
            self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()
            self.process = None

    def _normalize(self, context, formula):
        if self.process is None:
            cp = os.pathsep.join((str(self.directory/"classes"),str(self.source_root/"lib/*")))
            self.process = subprocess.Popen(["java","-Xmx512m","-XX:ActiveProcessorCount=2",
                        "-Dorg.slf4j.simpleLogger.defaultLogLevel=error","-cp",cp,"explorer.RewriteNormalizer"],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        self.sequence += 1
        req = dict(id=self.sequence,context=context,formula=formula)
        self.process.stdin.write((json.dumps(req)+"\n").encode())
        if not select.select([self.process.stdout],[],[],self.timeout)[0]:
            self.close()
            raise TimeoutError("Novelty normalization exceeded its time limit")
        line = self.process.stdout.readline()
        if not line:
            self.close()
            raise RuntimeError("Novelty normalization worker exited before producing a verdict")
        result = json.loads(line)
        if result.pop("id") != self.sequence or "error" in result:
            raise RuntimeError(f"Cannot normalize resolved formula {formula!r} in {context!r}: {result}")
        return result
