"""Fixed identities and artifact verification for chunk-order experiments."""
from __future__ import annotations

import json

import numpy as np
import torch

from connectome.boundary_norm_experiment import (
    REPO,
    ROOT,
    RUNS,
    SOURCE,
    SOURCE_META,
    TEACHER_META,
    digest,
    load_fixed_cohort,
    state_digest,
    unlinked_selection,
    validate_checkpoint,
)
from connectome.chunk_order_metrics import ARMS
from connectome.model import ModelConfig
from scripts.boundary_norm_prepare import shared_state, source_state

__all__ = ["ARMS", "EXPERIMENT", "PROTOCOL", "PROTOCOL_SHA256", "REPO", "RUNS", "TEACHER_META", "digest",
           "load_fixed_cohort", "make_initializers", "reference_selection", "role_directory", "role_parts",
           "source_receipt", "source_state", "topology", "unlinked_selection", "validate_checkpoint",
           "validate_initial_artifacts"]

PROTOCOL = REPO / "RESEARCH_20261029_CHUNK_ORDER.md"
PROTOCOL_SHA256 = "1c3ea0eceab4fa9a192a13ade891d425f751c1bcec32cbcf909deec6412be3b4"
RESOURCE_AMENDMENT = REPO / "RESEARCH_20261029_CHUNK_ORDER_MEMORY.md"
RESOURCE_SHA256 = "94178cc13e4ba3a3abee27c3304a188d910828fce4ecb6cdd4fdda760b339863"
TRAINING_MEMORY_FRACTION = .40
EXPERIMENT = "r15_chunk_order"
SOURCE_FILES = ("scripts/chunk_order_prepare.py", "scripts/chunk_order_eval.py", "scripts/chunk_order_train.py",
                "connectome/chunk_order_experiment.py", "connectome/chunk_order_metrics.py",
                "connectome/chunk_order.py", "connectome/moments.py", "connectome/train.py",
                "connectome/model.py", "connectome/boundary_norm.py", "connectome/data.py", "connectome/research_cohort.py",
                "connectome/input_prediction_metrics.py", "scripts/input_pretrain_eval.py",
                "connectome/boundary_norm_experiment.py", "scripts/boundary_norm_prepare.py")


def role_parts(role):
    arm, text = role.rsplit("_s", 1)
    if arm not in ARMS or text not in ("0", "1", "2"):
        raise ValueError("role must identify a fixed chunk-order arm and seed 0, 1 or 2")
    return arm, int(text)


def role_directory(role):
    role_parts(role)
    return RUNS / f"r15_order_{role}"


def source_receipt():
    if len(PROTOCOL_SHA256) != 64 or digest(PROTOCOL) != PROTOCOL_SHA256:
        raise ValueError("the frozen chunk-order protocol hash differs")
    if digest(RESOURCE_AMENDMENT) != RESOURCE_SHA256:
        raise ValueError("the frozen chunk-order resource amendment hash differs")
    return {"protocol_sha256": PROTOCOL_SHA256,
            "resource_amendment_sha256": RESOURCE_SHA256,
            "training_memory_fraction": TRAINING_MEMORY_FRACTION,
            "code_sha256": {name: digest(REPO / name) for name in SOURCE_FILES},
            "initial_source_sha256": digest(SOURCE), "initial_source_meta_sha256": digest(SOURCE_META),
            "teacher_meta_sha256": digest(TEACHER_META),
            "teacher_checkpoint_sha256": digest(TEACHER_META.parent / "best.pt"),
            "teacher_arrays_sha256": {split: digest(ROOT / split / "LA16.npy") for split in ("train", "valid")},
            "runtime": {"torch": torch.__version__, "numpy": np.__version__}}


def make_initializers(source, seed, cohort, sources):
    """Every arm gets exactly the same fresh ordinary parameters and fit statistics."""
    state = shared_state(source, seed)
    fingerprint = state_digest(state)
    results = {}
    for arm in ARMS:
        provenance = {"experiment": EXPERIMENT, "seed": seed, "arm": arm,
                      "shared_state_sha256": fingerprint, "sources": sources}
        checkpoint = {"config": ModelConfig().to_json(),
                      "state_dict": {name: value.clone() for name, value in state.items()},
                      "research_cohort": cohort.receipt, "chunk_order_initialization": provenance}
        validate_checkpoint(checkpoint, cohort, "base")
        results[arm] = checkpoint
    return results


def validate_initial_artifacts(initial, expected):
    checkpoint = torch.load(initial, map_location="cpu", weights_only=False)
    for key in ("config", "research_cohort", "chunk_order_initialization"):
        if checkpoint.get(key) != expected[key]:
            raise ValueError("initializer metadata differs from prescribed chunk-order initialization")
    actual = checkpoint.get("state_dict", {})
    if set(actual) != set(expected["state_dict"]) or any(
            not isinstance(actual[key], torch.Tensor) or actual[key].dtype != value.dtype
            or not torch.equal(actual[key], value) for key, value in expected["state_dict"].items()):
        raise ValueError("initializer weights differ from prescribed shared initialization")
    receipt_path = initial.parent / "initialization.json"
    receipt = json.loads(receipt_path.read_text())
    initial_hash = digest(initial)
    expected_receipt = {**expected["chunk_order_initialization"], "initial_sha256": initial_hash,
                        "cohort_sha256": expected["research_cohort"]["plan_sha256"]}
    if receipt != expected_receipt:
        raise ValueError("initializer receipt differs or is stale")
    return {"path": str(initial.resolve()), "sha256": initial_hash, "receipt_sha256": digest(receipt_path)}


def reference_selection(cohort, phase):
    if phase == "screen":
        return cohort.holdout_ids, [0]
    if phase == "confirm" and len(cohort.reserved_ids):
        return cohort.reserved_ids, [0, 1, 2]
    raise ValueError("screen or confirmation with a nonempty reserved cohort is required")


def topology(cohort, ids, phase):
    chains = np.load(RUNS / "probes/chain_ids_m2.npy", allow_pickle=False)
    teacher = json.loads(TEACHER_META.read_text())
    selection = unlinked_selection(ids, chains, cohort.receipt["n_train"], teacher)
    expected = {"screen": (144, 143), "confirm": (152, 150)}
    if (int(selection.sum()), len(np.unique(chains[ids[selection]]))) != expected[phase]:
        raise ValueError("teacher-unlinked partition differs from the frozen topology audit")
    return chains, selection
