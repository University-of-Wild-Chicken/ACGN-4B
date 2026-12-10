"""Verify the immutable dependency and the current artifact's Java worker build."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCK = ROOT / "deps/acgn.json"
BUILD_INPUTS = (
    "rl/equality_explorer/FormulaShape.java", "rl/equality_explorer/EqualityVerifier.java",
    "rl/equality_explorer/SemanticVerifier.java", "rl/equality_explorer/RewriteNormalizer.java",
    "rl/equality_explorer/TransferCheck.java", "rl/equality_explorer/rewrite_normalizer.py",
    "rl/equality_explorer/normalizer_runtime.py", "rl/equality_explorer/build_verifier.sh",
    "rl/equality_explorer/build_normalizer.sh", "scripts/verifier_build.sh",
)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def class_tree(directory):
    files = sorted(directory.rglob("*.class"))
    if not files:
        raise ValueError(f"No compiled Java classes in {directory}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(directory).as_posix().encode() + b"\0")
        digest.update(bytes.fromhex(file_sha(path)))
    return {"files": len(files), "sha256": digest.hexdigest()}


def release_identity(release):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(release), *args], text=True).strip()

    commit = git("rev-parse", "HEAD")
    locks = (LOCK, ROOT / "deps/acgn-v3.7.json")
    lock = next((spec for path in locks if path.is_file()
                 if (spec := json.loads(path.read_text()))["commit"] == commit), None)
    if lock is None or git("rev-parse", "refs/tags/" + lock["tag"]) != lock["tag_object"]:
        raise ValueError("Expected the pinned ACGN release tag and commit in " + str(release))
    paths = ("lib", "src", "scripts/proven-rules/parser")
    if git("diff", "--name-only", "HEAD", "--", *paths) or git("ls-files", "--others", "--", *paths):
        raise ValueError("ACGN build inputs differ from the frozen tree")
    declared = json.loads((release / "lib/dependencies.json").read_text())
    jars = {p.name: file_sha(p) for p in (release / "lib").glob("*.jar")}
    if jars != {name: item["sha256"] for name, item in declared.items()}:
        raise ValueError("ACGN runtime JARs differ from the frozen release")
    return lock


def receipt(classes, normalizer, semantic, release):
    normal = json.loads((normalizer / "build.json").read_text())
    if not normal["complete"] or normal["profile"] != "bounded-conjunction-carrier-v1-with-temporal-repeat":
        raise ValueError("Incorrect novelty normalizer build")
    lock = release_identity(release)
    inputs = BUILD_INPUTS
    if lock["tag"] == "v3.7":
        inputs = (*BUILD_INPUTS[:-1], "scripts/verifier_build_v37.sh")
    return {
        "format": 1,
        "acgn": lock,
        "inputs_sha256": {p: file_sha(ROOT / p) for p in inputs},
        "verifier_classes": class_tree(classes),
        "semantic_classes": class_tree(semantic),
        "normalizer_classes": class_tree(normalizer / "classes"),
        "normalizer_manifest_sha256": file_sha(normalizer / "build.json"),
    }


def verify_build(classes, normalizer, release=None):
    classes = Path(classes).resolve()
    normalizer = Path(normalizer).resolve()
    release = Path(release or ROOT / ".deps" / "acgn-v3.6").resolve()
    stored = json.loads((classes.parent / "build.json").read_text())
    # Using resolve lets callers symlink a sealed cohort's normalizer to this build.
    semantic = classes.parent.parent / "semantic" / "classes"
    if stored["build"] != receipt(classes, normalizer, semantic, release):
        raise ValueError("Verifier sources, classes, or normalizer differ from the recorded frozen build")
    return stored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("record", "verify", "check-release"))
    parser.add_argument("release", type=Path)
    parser.add_argument("build", type=Path, nargs="?")
    args = parser.parse_args()
    if args.operation == "check-release":
        release_identity(args.release)
        return
    if args.build is None:
        parser.error("record and verify require a build directory")
    verify = args.build / "verifier"
    classes = verify / "classes"
    normalizer = args.build / "normalizer"
    if args.operation == "record":
        result = receipt(classes, normalizer, args.build / "semantic/classes", args.release)
        report = {"build": result, "javac": subprocess.check_output(["javac", "-version"], text=True).strip()}
        (verify / "build.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    else:
        verify_build(classes, normalizer, args.release)


if __name__ == "__main__":
    main()
