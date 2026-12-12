"""Bind the hard-residual curriculum, demonstrations and six-seed evaluation before loading weights."""

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from audit_pivot32 import ROOT, file_hash, read, require, rows, write
from v37_audit_native import publish_rows
from v37_embargo import check
from v37_hard_proposals import OUT as PROPOSALS, stratified
from v37_hard_screen import load_curriculum, OUT as SCREEN
from v37_hard_train import training_plan
from v37_next_compare import EARLY, FRESH, HARD, TRAINED, UNTUNED
from v37_next_native import validate
from v37_next_search import registration

EXPERTS = HARD.parent / "hard-experts"
SCHEDULE = HARD / "curriculum.jsonl.gz"
DEMO = EXPERTS / "demonstrations.jsonl.gz"


def policy(root, arm):
    return dict(
        adapter=str((root / "training" / arm / "adapter").relative_to(ROOT)),
        training_baseline="v3.7",
    )


def freeze():
    check()
    for study in (UNTUNED, PROPOSALS, SCREEN, EXPERTS, HARD.parent / "escape-families"):
        validate(study)
    inputs = stratified(load_curriculum(), 706, 0, "rlvr-v1")
    require(
        all(r["status"] == "dead" and not r["candidate_keys"] for r in inputs),
        "Non-dead input",
    )
    require(len({r["input_key"] for r in inputs}) == 706, "Schedule collision")
    HARD.mkdir(parents=True, exist_ok=True)
    plan = HARD / "design.json"
    if not plan.exists():
        publish_rows(SCHEDULE, inputs)
    require(list(rows(SCHEDULE)) == inputs, "Changed training inputs")
    design = read(UNTUNED / "design.json")
    controls = design.pop("controls")
    design.update(
        question="Do hard training inputs and rejection-safe group credit improve search? Does audited multi-escape pretraining improve it further?",
        registered_utc=read(plan)["registered_utc"]
        if plan.exists()
        else datetime.now(timezone.utc).isoformat(),
        initialization="Untuned pinned Qwen3.5-4B in NF4 with a zero-contribution LoRA. No warm start from either control.",
        arms={
            "hard-a": policy(HARD, "hard-a"),
            "hard-b": policy(HARD, "hard-b"),
            "rloo-all": policy(TRAINED, "rloo-all"),
            "untuned": design["arms"]["untuned"],
        },
        training=training_plan(SCHEDULE, DEMO),
        selection="One shared 706-input, one-visit RLVR schedule, SHA256 order rlvr-v1 after CPU-dead filtering. Equal human/synthetic when available. Unique normalized contextual inputs. Exclude bare test-source matches. Multi-hop and dead inputs contribute independent offline expert targets to B only.",
        curriculum_origins=dict(Counter(r["origin"] for r in inputs)),
        demonstration_examples=sum(1 for _ in rows(DEMO)),
        evidence_sha256={
            p.name: file_hash(p / "SHA256SUMS")
            for p in (
                SCREEN,
                EXPERTS,
                PROPOSALS,
                UNTUNED,
                TRAINED,
                HARD.parent / "escape-families",
            )
        },
        registration_code_sha256=file_hash(Path(__file__)),
        seeds=list(EARLY + FRESH),
        pair_order=[
            ["hard-a", "hard-b"],
            ["hard-b", "hard-a"],
            ["hard-a", "hard-b"],
            ["untuned", "hard-b", "rloo-all", "hard-a"],
            ["hard-a", "rloo-all", "hard-b", "untuned"],
            ["rloo-all", "untuned", "hard-a", "hard-b"],
        ],
        reuse=dict(
            early_seeds=list(EARLY),
            untuned=str(UNTUNED.relative_to(ROOT)),
            standard=controls["study"],
        ),
        analysis="Fresh seeds 7497–7499 confirmatory, 7494–7496 separate paired replication, all six descriptive. Report A and B minus both controls, B minus A. For each metric use the same parent resample for every arm and seed. 10,000 percentile bootstrap replicates, seed 7493. Conditional on fixed checkpoints and search seeds. No multiplicity adjustment. No model or seed selection.",
        timeout_recovery="Use the pinned v37_timeout guard. Two typed timeouts require a concrete counterexample under the original declarations for negative adjudication. Never grant a timeout any positive credit.",
    )
    design["primary"] = design["primary"] + [
        "Wall seconds, SAT calls and CUDA stream seconds on the search ledger, including measured startup. Report training separately."
    ]
    if not plan.exists():
        write(plan, design)
    require(registration(HARD) == design, "Different registered settings")
    print(
        "Frozen",
        file_hash(plan),
        design["curriculum_origins"],
        design["demonstration_examples"],
        flush=True,
    )


if __name__ == "__main__":
    freeze()
