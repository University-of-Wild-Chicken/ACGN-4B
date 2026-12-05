"""Run a frozen cross-predicate transfer measurement with explicitly supplied artifacts.

The recipe directory supplies the assignment, prefix-preparation, and model
measurement programs from a study. This entry point binds them to this checkout
or to an ordered set of archived equality-explorer module directories.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import tempfile


STAGES = {
    "assign": "assign_training_exposures.py",
    "prepare": "prepare_transfer_roots.py",
    "measure": "measure_training_transfer.py",
}
PATHS = (
    "data", "bank", "embargo", "base", "base_receipt", "adapter", "classes",
    "normalizer", "normalizer_runtime", "semantic_classes", "release",
)
SHIM = """from pathlib import Path
from rl.equality_explorer.run_transfer_measurement import configured_bindings
globals().update(configured_bindings(Path(__file__).parent))
"""


def freeze(path, contents):
    if path.exists():
        if path.read_bytes() != contents:
            raise ValueError(f"Existing experiment binding differs at {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(contents)
        temporary = Path(stream.name)
    temporary.replace(path)


def configured_bindings(evidence):
    """Provide the names consumed by the frozen measurement scripts."""
    import hashlib
    from . import __path__ as package_path

    config = json.loads((evidence / "portable-transfer-config.json").read_bytes())
    package_path[:0] = config["module_dirs"]
    from . import hybrid_neural
    from .exclusion_mutation import SearchPool, mutation_menu
    from .exclusion_oracle import ExclusionOracle
    from .rewrite_retrieval import RewriteIndex, alpha_key, contextual_key, read_rows, write_rows
    from .score_exclusion import digest, read
    from .train import stable_seed

    args = SimpleNamespace(**{k: Path(v) for k, v in config["paths"].items()},
                           max_new_tokens=96, max_length=2048, temperature=.8, seed=12839)

    def put(path, value):
        text = json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n"
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            stream.write(text)
            temporary = Path(stream.name)
        temporary.replace(path)

    def fixed(path, value):
        if path.exists():
            # The JSON representation turns numeric histogram keys into strings.
            if read(path) != json.loads(json.dumps(value, allow_nan=False)):
                raise ValueError(f"Frozen experiment file differs at {path}")
        else:
            put(path, value)

    return dict(E=evidence, RUN=evidence.parent, T=evidence.parent / "training",
                DATA=args.data, BANK=args.bank, EMBARGO=args.embargo, args=args,
                json=json, hashlib=hashlib, Path=Path, net=hybrid_neural,
                RewriteIndex=RewriteIndex, alpha_key=alpha_key, contextual_key=contextual_key,
                read_rows=read_rows, write_rows=write_rows, SearchPool=SearchPool,
                mutation_menu=mutation_menu, ExclusionOracle=ExclusionOracle,
                stable_seed=stable_seed, digest=digest, read=read, put=put, fixed=fixed)


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", *STAGES))
    parser.add_argument("--recipe-dir", type=Path, required=True, help="Directory with the three frozen stage programs")
    parser.add_argument("--output", type=Path, required=True, help="New study root, or the same portable run when resuming")
    parser.add_argument("--module-dir", action="append", default=[], type=Path,
                        help="Optional archived equality-explorer module directory in lookup order")
    for name in PATHS:
        parser.add_argument("--" + name.replace("_", "-"), dest=name, required=True, type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    evidence = root / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    (root / "training").mkdir(exist_ok=True)
    with (root / "portable-transfer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources = {stage: (args.recipe_dir / filename).read_bytes() for stage, filename in STAGES.items()}
        paths = {name: str(getattr(args, name).resolve(strict=True)) for name in PATHS}
        config = dict(paths=paths, module_dirs=[str(p.resolve(strict=True)) for p in args.module_dir],
                      programs={STAGES[stage]: sha256(content).hexdigest() for stage, content in sources.items()},
                      launcher_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
        metadata = json.dumps(config, sort_keys=True, indent=2).encode() + b"\n"
        freeze(evidence / "portable-transfer-config.json", metadata)
        freeze(evidence / "training_bindings.py", SHIM.encode())
        for stage, content in sources.items():
            freeze(evidence / STAGES[stage], content)
        runtime = os.environ.copy()
        checkout = str(Path(__file__).resolve().parents[2])
        runtime["PYTHONPATH"] = os.pathsep.join(filter(None, [checkout, runtime.get("PYTHONPATH")]))
        runtime.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
        for stage in (STAGES if args.stage == "all" else (args.stage,)):
            subprocess.run([sys.executable, str(evidence / STAGES[stage])], check=True, env=runtime)


if __name__ == "__main__":
    main()
