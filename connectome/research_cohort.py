"""Verified train-row partitions shared by research pretraining and target fits.

Plans name split-local row indices, not seq_ix identifiers. Unassigned rows stay
excluded. The chain array is ordered train then valid; optional valid-chain
exclusion applies to every selected partition, including reserved confirmation.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from connectome.model import ModelConfig


@dataclass(frozen=True)
class ResearchCohort:
    fit_ids: np.ndarray
    holdout_ids: np.ndarray
    reserved_ids: np.ndarray
    receipt: dict


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _indices(value, name, n_train, allow_empty=False):
    _require(isinstance(value, list), f"{name} must be a JSON list of train row indices")
    _require(all(type(item) is int for item in value), f"{name} must contain only integer row indices")
    if not value and allow_empty:
        result = np.empty(0, np.int64)
    else:
        result = np.asarray(value)
        _require(result.ndim == 1 and result.dtype.kind in "iu" and len(result) > 0
                 and (result >= 0).all() and (result < n_train).all(), f"invalid {name}")
        result = result.astype(np.int64)
        _require((np.diff(result) > 0).all(), f"{name} must be sorted and unique")
    result.setflags(write=False)
    return result


def load_cohort_plan(path, *, n_train, seq_ix_path, chain_path) -> ResearchCohort:
    """Validate explicit IDs and known-chain disjointness before reading row data.

    Required plan keys: schema_version=1, n_train, train_seq_ix_sha256,
    chain_ids_sha256, n_chain_ids, fit_ids and holdout_ids. reserved_ids defaults
    to []; exclude_valid_chains defaults to false. Hashes cover complete local
    .npy files. No labels, masks, feature values or evaluation results are read.
    """
    path, seq_ix_path, chain_path = (Path(p) for p in (path, seq_ix_path, chain_path))
    plan_bytes = path.read_bytes()
    plan = json.loads(plan_bytes)
    _require(isinstance(plan, dict), "cohort plan must be a JSON object")
    required = {"schema_version", "n_train", "train_seq_ix_sha256", "chain_ids_sha256",
                "n_chain_ids", "fit_ids", "holdout_ids"}
    _require(required <= plan.keys(), "cohort plan is missing required fields")
    _require(type(plan["schema_version"]) is int and plan["schema_version"] == 1, "unsupported cohort schema")
    _require(type(plan["n_train"]) is int and plan["n_train"] == n_train and n_train > 0, "cohort n_train differs")
    _require(_sha256(seq_ix_path) == plan["train_seq_ix_sha256"], "train seq_ix hash differs")
    _require(_sha256(chain_path) == plan["chain_ids_sha256"], "recording-chain hash differs")
    seq_ix = np.load(seq_ix_path, allow_pickle=False)
    chains = np.load(chain_path, allow_pickle=False)
    _require(seq_ix.shape == (n_train,) and seq_ix.dtype.kind in "iu" and (seq_ix >= 0).all()
             and len(np.unique(seq_ix)) == n_train, "invalid train seq_ix mapping")
    _require(type(plan["n_chain_ids"]) is int and plan["n_chain_ids"] >= n_train
             and chains.shape == (plan["n_chain_ids"],) and chains.dtype.kind in "iu"
             and (chains >= 0).all(), "invalid complete recording-chain mapping")
    partitions = {name: _indices(plan.get(name, []), name, n_train, name == "reserved_ids")
                  for name in ("fit_ids", "holdout_ids", "reserved_ids")}
    partition_chains = {name: np.unique(chains[ids]) for name, ids in partitions.items()}
    names = tuple(partitions)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            _require(not np.intersect1d(partitions[left], partitions[right]).size,
                     f"sequence overlap between {left} and {right}")
            _require(not np.intersect1d(partition_chains[left], partition_chains[right]).size,
                     f"known-chain overlap between {left} and {right}")
    exclude_valid = plan.get("exclude_valid_chains", False)
    _require(type(exclude_valid) is bool, "exclude_valid_chains must be boolean")
    if exclude_valid:
        valid_chains = np.unique(chains[n_train:])
        for name, selected_chains in partition_chains.items():
            _require(not np.intersect1d(selected_chains, valid_chains).size,
                     f"{name} overlaps a valid recording chain")
    receipt = {"schema_version": 1, "plan_path": str(path.resolve()),
               "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(), "n_train": n_train,
               "train_seq_ix_path": str(seq_ix_path.resolve()), "train_seq_ix_sha256": plan["train_seq_ix_sha256"],
               "chain_path": str(chain_path.resolve()), "chain_ids_sha256": plan["chain_ids_sha256"],
               "n_chain_ids": len(chains), "exclude_valid_chains": exclude_valid,
               **{name: ids.tolist() for name, ids in partitions.items()},
               "chain_counts": {name: len(values) for name, values in partition_chains.items()},
               "unassigned_count": n_train - sum(len(ids) for ids in partitions.values()),
               "limitation": "Disjointness is limited to the supplied known recording-chain map."}
    return ResearchCohort(**partitions, receipt=receipt)


def _model_semantics(value):
    if isinstance(value, ModelConfig):
        value = value.to_json()
    if isinstance(value, dict):
        value = json.dumps(value)
    _require(isinstance(value, str), "initializer requires an explicit ModelConfig")
    try:
        raw = json.loads(value)
        _require(isinstance(raw, dict) and isinstance(raw.get("extra", {}), dict), "invalid initializer ModelConfig")
        config = json.loads(ModelConfig.from_json(json.dumps(raw)).to_json())
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError("invalid initializer ModelConfig") from error
    config["extra"] = {key: value for key, value in config["extra"].items() if value}
    if not config["head_hidden"]:
        config["head_act"] = "unused"
    return config


def validate_initializer(checkpoint, *, cohort, config):
    """Require the same verified partition and forward semantics before loading weights."""
    _require(isinstance(checkpoint, dict), "initializer must be a checkpoint mapping")
    receipt = checkpoint.get("research_cohort")
    _require(isinstance(receipt, dict) and receipt.get("plan_sha256") == cohort.receipt["plan_sha256"],
             "initializer cohort-plan hash differs or is missing")
    _require(_model_semantics(checkpoint.get("config")) == _model_semantics(config),
             "initializer ModelConfig semantics differ")
