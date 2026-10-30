"""Frozen identities and checkpoint contracts for joint recurrent attention."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from connectome.boundary_norm_experiment import (
    COHORT_SHA256,
    REPO,
    SOURCE,
    TEACHER_META,
    digest,
    load_fixed_cohort,
    state_digest,
    unlinked_selection,
)
from connectome.data import ROOT
from connectome.local_attention import LocalAttentionModel
from connectome.model import ModelConfig
from scripts.boundary_norm_prepare import shared_state, source_state

__all__ = ["ARMS", "COHORT_PATH", "COHORT_SHA256", "DIRECTORY", "EXPERIMENT", "MODES",
           "PROTOCOL_SHA256", "RECIPE", "cohort_selection", "digest", "load_fixed_cohort",
           "load_model", "make_initializers", "role_directory", "sources", "validate_final", "write_json"]

EXPERIMENT = "r17_local_attention"
DIRECTORY = REPO / "runs" / EXPERIMENT
PROTOCOL = REPO / "RESEARCH_20261030_LOCAL_ATTENTION.md"
PROTOCOL_SHA256 = "58f8907c4458afe4495df7a4ce773b3b15d040bc94c7cb11045d587a82e6c3b6"
COHORT_PATH = REPO / "runs/r12_input_pretraining/cohort.json"
ARMS = ("attention", "instant", "base")
MODES = ("p3", "all")
RECIPE = {"epochs": 6, "batch": 128, "chunk": 1000, "lr": .002, "wd": .0001,
          "warmup_frac": .03, "clip": 1., "p_name": "P3", "distill": "LA16",
          "distill_alpha": 1., "row_floor": .05, "no_valid_eval": True}
SOURCE_FILES = (
    "connectome/local_attention.py", "connectome/local_attention_experiment.py",
    "connectome/local_attention_metrics.py", "scripts/local_attention_train.py",
    "scripts/local_attention_eval.py", "connectome/chunk_order.py", "connectome/train.py",
    "connectome/model.py", "connectome/data.py", "connectome/moments.py",
    "connectome/research_cohort.py", "connectome/input_prediction_metrics.py",
    "connectome/boundary_norm_experiment.py", "scripts/boundary_norm_prepare.py",
    "scripts/chunk_order_train.py",
)


def role_directory(arm, seed):
    if arm not in ARMS or type(seed) is not int or seed not in (0, 1, 2):
        raise ValueError("a fixed arm and model seed are required")
    return DIRECTORY / f"{arm}_s{seed}"


def sources():
    if digest(PROTOCOL) != PROTOCOL_SHA256:
        raise ValueError("fixed attention protocol differs")
    return {"protocol_sha256": PROTOCOL_SHA256,
            "code_sha256": {name: digest(REPO / name) for name in SOURCE_FILES},
            "initializer_sha256": digest(SOURCE), "cohort_sha256": digest(COHORT_PATH),
            "teacher_meta_sha256": digest(TEACHER_META),
            "teacher_checkpoint_sha256": digest(TEACHER_META.parent / "best.pt"),
            "teacher_train_sha256": digest(ROOT / "train/LA16.npy"),
            "runtime": {"torch": torch.__version__, "numpy": np.__version__}}


def make_initializers(cohort, seed, provenance):
    common = shared_state(source_state(cohort), seed)
    result = {}
    for arm in ARMS:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = LocalAttentionModel(arm, seed=seed)
        model.load_state_dict({**model.state_dict(), **common}, strict=True)
        state = model.state_dict()
        if any(not torch.equal(state[name], value) for name, value in common.items()):
            raise ValueError("ordinary initialization differs across arms")
        result[arm] = {"config": ModelConfig().to_json(), "state_dict": state,
                       "experiment": EXPERIMENT, "arm": arm, "seed": seed,
                       "research_cohort": cohort.receipt, "sources": provenance,
                       "common_state_sha256": state_digest(common)}
    added = set(result["attention"]["state_dict"]) - set(common)
    if not added or any(not torch.equal(result["attention"]["state_dict"][name],
                                       result["instant"]["state_dict"][name]) for name in added):
        raise ValueError("added initial tensors differ between the matched branches")
    return result


def load_model(checkpoint):
    arm, seed = checkpoint.get("arm"), checkpoint.get("seed")
    role_directory(arm, seed)
    if (checkpoint.get("experiment") != EXPERIMENT
            or checkpoint.get("config") != ModelConfig().to_json()):
        raise ValueError("checkpoint does not identify this exact architecture")
    model = LocalAttentionModel(arm, seed=seed)
    state = checkpoint.get("state_dict", {})
    if not state or any(value.dtype != torch.float32 or not torch.isfinite(value).all()
                        for value in state.values()):
        raise ValueError("checkpoint tensors must be finite float32")
    model.load_state_dict(state, strict=True)
    if (model.feat_std <= 0).any():
        raise ValueError("feature scales must remain positive")
    return model


def validate_final(arm, seed, cohort, provenance):
    directory = role_directory(arm, seed)
    checkpoint = torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
    if checkpoint.get("arm") != arm or checkpoint.get("seed") != seed:
        raise ValueError("final checkpoint does not match the requested arm and seed")
    meta = json.loads((directory / "meta.json").read_text())
    records = [json.loads(line) for line in (directory / "log.jsonl").read_text().splitlines()]
    initial = torch.load(directory / "initial.pt", map_location="cpu", weights_only=False)
    expected = make_initializers(cohort, seed, provenance)[arm]
    if (state_digest(initial["state_dict"]) != state_digest(expected["state_dict"])
            or any(initial.get(key) != expected[key] for key in expected if key != "state_dict")):
        raise ValueError("saved initialization does not match the declared fresh model")
    if (meta.get("recipe") != RECIPE or meta.get("arm") != arm or meta.get("seed") != seed
            or meta.get("sources") != provenance or meta.get("research_cohort") != cohort.receipt
            or meta.get("initial_sha256") != digest(directory / "initial.pt")
            or meta.get("optimizer_steps") != 9360 or checkpoint.get("optimizer_steps") != 9360
            or checkpoint.get("meta_sha256") != digest(directory / "meta.json")
            or checkpoint.get("research_cohort") != cohort.receipt
            or checkpoint.get("sources") != provenance
            or [row.get("epoch") for row in records] != list(range(6))
            or records[-1].get("optimizer_steps") != 9360
            or any(not np.isfinite(row.get("train_loss", np.nan)) for row in records)
            or any(key.startswith("valid") for row in records for key in row)):
        raise ValueError("final checkpoint recipe, provenance or completed budget differs")
    load_model(checkpoint)
    for name in ("feat_mean", "feat_std", "ema_alphas"):
        if not torch.equal(checkpoint["state_dict"][name], initial["state_dict"][name]):
            raise ValueError("fitting-only feature buffers changed")
    return checkpoint, {"path": str(directory / "last.pt"),
                        **{f"{name}_sha256": digest(directory / name)
                           for name in ("initial.pt", "meta.json", "log.jsonl", "last.pt")}}


def cohort_selection(cohort, phase):
    if phase == "screen":
        ids, seeds, expected = cohort.holdout_ids, [0], (144, 143)
    elif phase == "confirm":
        ids, seeds, expected = cohort.reserved_ids, [0, 1, 2], (152, 150)
    else:
        raise ValueError("phase must be screen or confirm")
    chains = np.load(REPO / "runs/probes/chain_ids_m2.npy", allow_pickle=False)
    teacher = json.loads(TEACHER_META.read_text())
    unlinked = unlinked_selection(ids, chains, cohort.receipt["n_train"], teacher)
    if (int(unlinked.sum()), len(np.unique(chains[ids[unlinked]]))) != expected:
        raise ValueError("teacher-unlinked cohort topology differs")
    return ids, seeds, chains[ids], unlinked


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
