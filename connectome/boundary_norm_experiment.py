"""Identity and provenance boundaries for the fixed normalization experiment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from connectome.data import ROOT
from connectome.model import ModelConfig, SeqModel
from connectome.research_cohort import load_cohort_plan, validate_initializer

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
PROTOCOL = REPO / "RESEARCH_20261029_BOUNDARY_NORM.md"
PROTOCOL_SHA256 = "22bda5cd8bfe565bb8464c2d4390b8acbabfd6e4f2840e3470651b27a66a10c2"
EXPERIMENT = "r14_boundary_norm"
COHORT_SHA256 = "9303d3ac3c62535ced248ba07cb256e8302847d55b2e09166dbb534d2f78c7b7"
SOURCE = RUNS / "r12_input_pre_s0/initial.pt"
SOURCE_META = SOURCE.parent / "meta.json"
TEACHER_META = RUNS / "tcn_la16/meta.json"
ARMS = ("layer", "affine", "base")
MODES = {"base": "", "affine": "affine", "layer": "layer"}
SOURCE_FILES = ("scripts/boundary_norm_prepare.py", "scripts/boundary_norm_eval.py",
                "connectome/boundary_norm_experiment.py", "connectome/boundary_norm_metrics.py",
                "connectome/boundary_norm.py", "connectome/model.py", "connectome/train.py",
                "connectome/data.py", "connectome/research_cohort.py",
                "connectome/input_prediction_metrics.py", "scripts/input_pretrain_eval.py")


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def fixed_config(arm):
    if arm not in MODES:
        raise ValueError("unknown normalization arm")
    return ModelConfig(extra={"boundary_norm": MODES[arm]} if MODES[arm] else {})


def role_parts(role):
    arm, text = role.rsplit("_s", 1)
    if arm not in MODES or text not in ("0", "1", "2"):
        raise ValueError("role must identify a fixed arm and seed 0, 1 or 2")
    return arm, int(text)


def role_directory(role):
    role_parts(role)
    return RUNS / f"r14_boundary_{role}"


def load_fixed_cohort(path):
    if digest(path) != COHORT_SHA256:
        raise ValueError("the fixed cohort-plan hash differs")
    seq_path, chain_path = ROOT / "train/seq_ix.npy", RUNS / "probes/chain_ids_m2.npy"
    count = len(np.load(seq_path, mmap_mode="r", allow_pickle=False))
    cohort = load_cohort_plan(path, n_train=count, seq_ix_path=seq_path, chain_path=chain_path)
    if (not cohort.receipt["exclude_valid_chains"]
            or tuple(map(len, (cohort.fit_ids, cohort.holdout_ids, cohort.reserved_ids))) != (10051, 200, 200)):
        raise ValueError("the fixed fitting/screen/reserved partition differs")
    return cohort


def validate_checkpoint(checkpoint, cohort, arm):
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("config"), str):
        raise TypeError("checkpoint requires an explicit ModelConfig JSON string")
    config = fixed_config(arm)
    validate_initializer(checkpoint, cohort=cohort, config=config)
    state = checkpoint.get("state_dict")
    if (not isinstance(state, dict) or not state
            or any(not isinstance(value, torch.Tensor) or not torch.isfinite(value).all() for value in state.values())):
        raise ValueError("checkpoint requires finite state tensors")
    model = SeqModel(config)
    expected = model.state_dict()
    if set(state) != set(expected) or any(state[name].shape != value.shape or state[name].dtype != value.dtype
                                         for name, value in expected.items()):
        raise ValueError("checkpoint tensor shape or FP32 dtype differs")
    model.load_state_dict(state, strict=True)
    if (state["feat_std"] <= 0).any():
        raise ValueError("feature standard deviations must be positive")
    return config


def state_digest(state):
    hasher = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        hasher.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        hasher.update(value.numpy().tobytes())
    return hasher.hexdigest()


def source_receipt():
    if digest(PROTOCOL) != PROTOCOL_SHA256:
        raise ValueError("the frozen normalization protocol hash differs")
    return {"protocol_sha256": PROTOCOL_SHA256,
            "code_sha256": {name: digest(REPO / name) for name in SOURCE_FILES},
            "initial_source_sha256": digest(SOURCE), "initial_source_meta_sha256": digest(SOURCE_META),
            "teacher_meta_sha256": digest(TEACHER_META),
            "teacher_checkpoint_sha256": digest(TEACHER_META.parent / "best.pt"),
            "teacher_arrays_sha256": {split: digest(ROOT / split / "LA16.npy") for split in ("train", "valid")},
            "runtime": {"torch": torch.__version__, "numpy": np.__version__}}


def unlinked_selection(ids, chains, n_train, teacher_meta):
    """Use topology and the historical teacher recipe, never predictions or labels."""
    args = teacher_meta.get("args", {})
    if any(args.get(key) != value for key, value in {"lookahead": 16, "seed": 0, "epochs": 2}.items()):
        raise ValueError("historical LA16 teacher recipe differs")
    chains, ids = np.asarray(chains), np.asarray(ids)
    if (chains.ndim != 1 or chains.dtype.kind not in "iu" or len(chains) < n_train
            or ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids)
            or (ids < 0).any() or (ids >= n_train).any() or n_train <= 400):
        raise ValueError("invalid teacher/reference chain identities")
    fit = np.sort(np.random.default_rng(0).permutation(n_train)[400:])
    if np.intersect1d(ids, fit).size:
        raise ValueError("reference row occurs in historical teacher fitting rows")
    return ~np.isin(chains[ids], np.unique(chains[fit]))
