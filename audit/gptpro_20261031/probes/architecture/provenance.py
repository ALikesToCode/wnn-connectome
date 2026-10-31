"""Reject known B/all-validation fitting and unknown initializer histories.

This validates direct fitting history only. Teacher selection, P3 fitting, B reuse,
and unknown recording links are separately disclosed, never certified away.
"""
import hashlib
import json
from pathlib import Path

from connectome import data


def digest(path):
    path = Path(path).resolve()
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while part := stream.read(1024*1024):
            h.update(part)
    return {"path": str(path), "sha256": h.hexdigest()}


def verify_history(path, checkpoint, *, allow_valid_a=False):
    allowed = {"train", "valid-a"} if allow_valid_a else {"train"}
    if checkpoint.get("architecture_format") == "connectome_architecture_pilot_v2":
        meta = checkpoint.get("metadata", {})
        stage = meta.get("arguments", {}).get("training_split")
        if stage not in allowed or meta.get("complete") is not True:
            raise ValueError("initializer/replay requires a completed allowed-stage pilot")
        history = meta.get("initializer_history")
        if not isinstance(history, list) or not history or any(h.get("stage") not in allowed for h in history):
            raise ValueError("unknown or disallowed initializer ancestry")
        return [{"checkpoint": digest(path), "stage": stage, "metadata_embedded": True}, *history]
    if checkpoint.get("architecture_format"):
        raise ValueError("unsupported architecture checkpoint version")
    repo = Path(data.__file__).resolve().parents[1]
    history, seen = [], set()
    current = Path(path).resolve()
    while True:
        if current in seen:
            raise ValueError("initializer ancestry cycle")
        seen.add(current)
        meta_path = current.with_name("meta.json")
        if not meta_path.is_file():
            raise ValueError(f"missing initializer metadata: {meta_path}; filename is not a train-only receipt")
        meta = json.loads(meta_path.read_text())
        args = meta.get("args", {})
        if not all(k in args for k in ("train_on_valid", "no_train_data", "init")):
            raise ValueError("initializer metadata lacks explicit fitting/ancestry flags")
        valid = args["train_on_valid"]
        stage = "train" if valid == "" and args["no_train_data"] is False else "valid-a" if valid == "A" else "invalid"
        if stage not in allowed:
            raise ValueError("initializer fitted validation B/all, has unknown history, or lacks train-only fitting receipt")
        history.append({"checkpoint": digest(current), "metadata": digest(meta_path), "stage": stage,
                        "fitting_flags": {k: args.get(k) for k in ("train_on_valid", "no_train_data", "init", "holdout", "cohort_plan")}})
        if not args["init"]:
            break
        ancestor = Path(args["init"])
        current = (ancestor if ancestor.is_absolute() else repo/ancestor).resolve()
        if not current.is_file():
            raise ValueError(f"initializer ancestor is missing: {current}")
    return history
