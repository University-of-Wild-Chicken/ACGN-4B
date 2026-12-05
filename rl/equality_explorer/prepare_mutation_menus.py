"""Prepare ordinary and capped source-only mutation menus and their exclusion keys."""
import argparse
from collections import Counter
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .mutation_membership import normalize_menu
from .exclusion_mutation import digest, mutation_menu, write_json
from .rewrite_normalizer import RewriteNormalizer
from .verifier import Verifier


def prepare(schedule, output, *, normalizer, classes, release, normalizer_runtime=None):
    """Calculate identity keys without consulting held-out answers or discovery labels."""
    factory = RewriteNormalizer
    if normalizer_runtime is not None:
        spec = importlib.util.spec_from_file_location("mutation_menu_normalizer", normalizer_runtime)
        runtime = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runtime)
        factory = runtime.bind()
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    identities = set()
    with ExitStack() as stack:
        norm = stack.enter_context(factory(normalizer, release))
        verify = stack.enter_context(Verifier(classes, release))
        stage = stack.enter_context(NamedTemporaryFile(mode="w", dir=output.parent, delete=False))
        stage_path = Path(stage.name)
        try:
            with schedule.open() as inputs:
                for line in inputs:
                    row = json.loads(line)
                    key = row["input_key"]
                    if key in identities:
                        raise ValueError("Duplicate scheduled predicate")
                    identities.add(key)
                    context, source = row["context"], row["source"]
                    full = mutation_menu(context, source)
                    capped = mutation_menu(context, source, proposal_limit=10)
                    if not set(capped).issubset(full):
                        raise ValueError("Capped menu is outside the full source-mutation menu")
                    keys, unresolved = normalize_menu(full, context, norm.normalize,
                                                      lambda candidate: verify.score(context, source, candidate))
                    counts["untyped"] += sum(value is None for value in keys.values())
                    counts["normalized"] += sum(value is not None for value in keys.values())
                    counts["unresolved_options"] += len(unresolved)
                    item = dict(id=row["id"], input_key=key, keys=keys, uniform32=full, uniform10=capped,
                                unresolved_menu=unresolved)
                    stage.write(json.dumps(item, allow_nan=False) + "\n")
                    counts.update(inputs=1, uniform32=len(full), uniform10=len(capped))
            if not identities:
                raise ValueError("Empty schedule")
            stage.close()
            stage_path.replace(output)
        finally:
            stage_path.unlink(missing_ok=True)
    receipt = dict(complete=True, counts=counts, menu_sha256=digest(output), schedule_sha256=digest(schedule),
                   normalizer_sha256=digest(normalizer / "build.json"),
                   normalizer_runtime_sha256=digest(normalizer_runtime) if normalizer_runtime else None,
                   strict_class_sha256=digest(classes / "explorer/EqualityVerifier.class"),
                   builder_sha256=digest(Path(__file__)))
    write_json(output.with_suffix(".build.json"), receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("schedule", "normalizer", "classes", "release", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--normalizer-runtime", type=Path,
                        help="Optional alternative normalizer provider exposing bind()")
    args = parser.parse_args()
    print(json.dumps(prepare(**vars(args))), flush=True)


if __name__ == "__main__":
    main()
