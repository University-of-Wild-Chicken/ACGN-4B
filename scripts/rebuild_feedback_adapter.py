#!/usr/bin/env python3
"""Rebuild the published feedback ablation from the original direct-RLVR adapter on CPU."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/feedback-ablation"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def selection():
    receipts = json.loads((EVIDENCE / "provenance.json").read_text())
    for filename, expected in receipts["files_sha256"].items():
        verified(EVIDENCE / filename, expected)
    sealed = json.loads((EVIDENCE / "selected-mask.json").read_text())
    eligible = []
    with (EVIDENCE / "orientation-fit-scores.jsonl").open() as f:
        for row in map(json.loads, f):
            whole = row["fit"]
            signed = all(part["bad"] > 0 and part["bad_contrast"] > 0 for part in row["fit_halves"])
            small_novel = (max(0, whole["novel"]) <= .25 * whole["bad"] and
                           max(0, whole["novel_contrast"]) <= .25 * whole["bad_contrast"])
            keep = signed and whole["bad"] > 0 and whole["bad_contrast"] > 0 and small_novel
            merit = whole["bad_contrast"] - max(0, whole["novel_contrast"])
            if keep != row["eligible"] or merit != row["score"]:
                raise ValueError("Candidate eligibility disagrees with the sealed selection scores")
            if keep:
                eligible.append((-merit, row["module"], row["index"] - 1, row["vector"]))
    vectors, positions = defaultdict(list), defaultdict(list)
    count = 0
    for _, module, index, vector in sorted(eligible):
        if len(vectors[module]) < 8 and count < 256:
            vectors[module].append(vector)
            positions[module].append(index)
            count += 1
    if (positions != sealed["mask"] or vectors != sealed["vectors"] or count != sealed["removed"]
        or len(eligible) != sealed["eligible_directions"]):
        raise ValueError("The rescored orientation mask differs from the frozen mask")
    return vectors


def rebuild(parent, output, vectors):
    import torch
    from safetensors.torch import load_file, save_file

    index = json.loads((ROOT / "evidence/adapter-index.json").read_text())["adapters"]
    source = index["direct706"]["files"]
    expected = index["feedback_ablation"]["files"]
    for filename, receipt in source.items():
        verified(parent / filename, receipt["sha256"])
    if output.exists():
        raise ValueError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    weights = load_file(str(parent / "adapter_model.safetensors"), device="cpu")
    for module, directions in vectors.items():
        a = weights[module + ".lora_A.weight"].double()
        b_key = module + ".lora_B.weight"
        b = weights[b_key].double()
        qb, rb = torch.linalg.qr(b, mode="reduced")
        _, ra = torch.linalg.qr(a.T, mode="reduced")
        left, _, _ = torch.linalg.svd(rb @ ra.T, full_matrices=False)
        u = qb @ left
        pivots = u.abs().argmax(dim=0)
        u *= torch.sign(u[pivots, torch.arange(u.shape[1])])[None, :]
        v = torch.tensor(directions, dtype=torch.float64).T.contiguous()
        d = u @ v
        identity = torch.eye(d.shape[1], dtype=torch.float64)
        if not torch.allclose(d.T @ d, identity, atol=1e-10, rtol=0):
            raise ValueError(f"Nonorthonormal selected directions: {module}")
        weights[b_key] = (b - d @ (d.T @ b)).float()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".feedback-") as scratch:
        stage = Path(scratch) / "adapter"
        stage.mkdir()
        save_file(weights, str(stage / "adapter_model.safetensors"), metadata={"format": "pt"})
        shutil.copyfile(parent / "adapter_config.json", stage / "adapter_config.json")
        for filename, receipt in expected.items():
            verified(stage / filename, receipt["sha256"])
        stage.rename(output)
    return expected["adapter_model.safetensors"]["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, help="verified direct706 adapter directory")
    parser.add_argument("--output", type=Path, help="fresh output adapter directory")
    args = parser.parse_args()
    if bool(args.parent) != bool(args.output):
        parser.error("supply --parent and --output together, or omit both to replay selection only")
    vectors = selection()
    print(f"Reconstructed {sum(map(len, vectors.values()))} selected directions across {len(vectors)} projections.")
    if args.parent:
        digest = rebuild(args.parent, args.output, vectors)
        print(f"Verified edited weights {digest} in {args.output}")


if __name__ == "__main__":
    main()
