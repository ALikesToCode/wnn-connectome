"""Evaluate the frozen training-cohort input-pretraining screen or confirmation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from connectome.data import ROOT, WARMUP, Prefetcher, Split
from connectome.input_prediction_metrics import (
    ARMS,
    MODES,
    decision_gates,
    paired_summary,
    sequence_moments,
)
from connectome.model import EVENT_GROUPS, ModelConfig, SeqModel
from connectome.research_cohort import load_cohort_plan, validate_initializer

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
PROTOCOL = REPO / "RESEARCH_20261029_INPUT_PRETRAINING.md"
EXPERIMENT = "r12_input_pretraining"
SOURCE_FILES = ("scripts/input_pretrain_eval.py", "connectome/input_prediction_metrics.py",
                "connectome/research_cohort.py", "connectome/model.py", "connectome/data.py",
                "scripts/input_pretrain.py", "connectome/input_prediction.py", "connectome/train.py",
                "connectome/input_prediction_data.py")


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def phase_selection(cohort, phase):
    if phase == "screen":
        return cohort.holdout_ids, [0]
    if phase == "confirm" and len(cohort.reserved_ids):
        return cohort.reserved_ids, [0, 1, 2]
    raise ValueError("screen or confirm with a nonempty reserved cohort is required")


def role_paths(seeds):
    return {f"{arm}_s{seed}": RUNS / f"r12_input_{arm}_s{seed}" / "last.pt"
            for seed in seeds for arm in ARMS}


def validate_checkpoint(checkpoint, cohort):
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("config"), str):
        raise TypeError("checkpoint config must be the explicit ModelConfig JSON string")
    config = ModelConfig.from_json(checkpoint["config"])
    validate_initializer(checkpoint, cohort=cohort, config=ModelConfig(hidden=128, d_in=128, layers=2))
    state = checkpoint.get("state_dict")
    if not isinstance(state, dict) or not state:
        raise ValueError("checkpoint requires a production state_dict")
    if any(not isinstance(value, torch.Tensor) or not torch.isfinite(value).all() for value in state.values()):
        raise ValueError("checkpoint weights must be finite tensors")
    SeqModel(config).load_state_dict(state, strict=True)
    return config


def validate_target_recipe(role, meta, cohort):
    arm, seed_text = role.rsplit("_s", 1)
    seed = int(seed_text)
    initializers = {"ssl": RUNS / f"r12_input_pre_s{seed}/last.pt",
                    "extra": RUNS / f"r12_input_extra_pre_s{seed}/last.pt",
                    "base": RUNS / f"r12_input_pre_s{seed}/initial.pt"}
    args = meta.get("args", {})
    required = {"epochs": 4, "seed": seed, "batch": 128, "chunk": 1000,
                "lr": .002, "wd": .0001, "warmup_frac": .03, "clip": 1.,
                "amp": "none", "loss": "mse", "row_weight": 1., "row_floor": .05,
                "p_name": "P3", "no_valid_eval": True, "eval_every": 99}
    inactive = ("train_on_valid", "no_train_data", "max_train", "bag_frac", "folds",
                "distill", "online_teacher", "distill_online", "distill_schedule", "freeze",
                "seq_weight", "seq_mixup", "event_aux", "aux", "feat_kd_dim", "state_replay",
                "aug_scale", "aug_shift", "aug_noise", "aug_group_drop", "dens_drop",
                "input_whiten", "weight_ema")
    initial = REPO / args.get("init", "")
    if (any(args.get(key) != value for key, value in required.items())
            or any(args.get(key) for key in inactive)
            or initial.resolve() != initializers[arm].resolve()
            or meta.get("n_train") != len(cohort.fit_ids)
            or meta.get("optimizer_steps") != (len(cohort.fit_ids) // 128) * 20 * 4):
        raise ValueError(f"{role} does not match its fixed label-only recipe and initializer")
    return {"path": str(initial.resolve()), "sha256": digest(initial)}


def load_checkpoints(cohort, seeds):
    checkpoints, receipts = {}, {}
    for role, path in role_paths(seeds).items():
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        validate_checkpoint(checkpoint, cohort)
        meta_path, log_path = path.parent / "meta.json", path.parent / "log.jsonl"
        meta = json.loads(meta_path.read_text())
        args = meta.get("args", {})
        seed = int(role.rsplit("_s", 1)[1])
        if (args.get("name") != path.parent.name or args.get("seed") != seed or args.get("epochs") != 4
                or meta.get("research_cohort", {}).get("plan_sha256") != cohort.receipt["plan_sha256"]):
            raise ValueError(f"{role} metadata does not match its fixed final run")
        initializer = validate_target_recipe(role, meta, cohort)
        records = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
        if not records or records[-1].get("epoch") != 3:
            raise ValueError(f"{role} has no completed fourth-epoch record")
        checkpoints[role] = checkpoint
        receipts[role] = {"run": path.parent.name, "checkpoint_path": str(path.resolve()),
                          "checkpoint_sha256": digest(path), "meta_sha256": digest(meta_path),
                          "log_sha256": digest(log_path), "cohort_sha256": cohort.receipt["plan_sha256"],
                          "initializer": initializer,
                          "config_sha256": hashlib.sha256(checkpoint["config"].encode()).hexdigest()}
    return checkpoints, receipts


def input_screen_receipt(cohort):
    directory = RUNS / "r12_input_pre_s0"
    path, checkpoint_path = directory / "input_screen.json", directory / "last.pt"
    metrics = json.loads(path.read_text())
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    validate_checkpoint(checkpoint, cohort)
    if "input_pretraining" not in checkpoint:
        raise ValueError("input screen requires the final input-stage checkpoint")
    meta_path, log_path = directory / "meta.json", directory / "log.jsonl"
    meta = json.loads(meta_path.read_text())
    records = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    if (meta.get("args", {}).get("name") != directory.name
            or meta.get("args", {}).get("seed") != 0 or meta.get("args", {}).get("epochs") != 2
            or meta.get("research_cohort", {}).get("plan_sha256") != cohort.receipt["plan_sha256"]
            or metrics.get("sequences") != len(cohort.holdout_ids) or metrics.get("count", 0) <= 0
            or not records or records[-1].get("epoch") != 1
            or checkpoint["input_pretraining"].get("steps") != meta.get("optimizer_steps")):
        raise ValueError("input screen does not match the fixed screening run/cohort")
    for name in ("prediction", "zero", "fit_mean"):
        values = np.asarray(metrics.get("per_component", {}).get(name), dtype=np.float64)
        if values.shape != (336,) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("input screen must retain 336 finite component losses per baseline")
        if not np.isclose(values.mean(), metrics.get(name, np.nan), rtol=1e-12, atol=1e-12):
            raise ValueError("input aggregate loss differs from its component losses")
    return {"path": str(path.resolve()), "sha256": digest(path),
            "checkpoint_path": str(checkpoint_path.resolve()), "checkpoint_sha256": digest(checkpoint_path),
            "meta_sha256": digest(meta_path), "log_sha256": digest(log_path), "metrics": metrics,
            "descriptive_skill": input_skill_groups(metrics)}


def input_skill_groups(metrics):
    """Fixed feature groups describe skill without changing the aggregate gate."""
    names = ("i0_prices", "i0_volumes", "i0_trades", "i1_prices", "i1_volumes", "i1_trades", "a0_a7")
    components = {name: np.asarray(values).reshape(3, 112) for name, values in metrics["per_component"].items()}
    report = {}
    for index, horizon in enumerate((16, 64, 256)):
        report[str(horizon)] = {}
        for name, (lo, hi) in zip(names, EVENT_GROUPS, strict=True):
            losses = {key: float(value[index, lo:hi].mean()) for key, value in components.items()}
            report[str(horizon)][name] = {**losses, **{
                f"skill_vs_{baseline}": 1 - losses["prediction"] / losses[baseline]
                if losses[baseline] > 0 else None for baseline in ("zero", "fit_mean")}}
    return report


def verify_screen_receipt(path, cohort, checkpoints, sources, input_receipt, expected_chains):
    """This barrier runs before creating the row-data reader for confirmation."""
    if path is None:
        raise ValueError("confirmation requires --screen-result with an existing passed screen")
    path = Path(path)
    receipt = json.loads(path.read_text())
    if (receipt.get("schema_version") != 1 or receipt.get("experiment") != EXPERIMENT
            or receipt.get("phase") != "screen" or receipt.get("passed") is not True
            or receipt.get("cohort_sha256") != cohort.receipt["plan_sha256"]
            or receipt.get("sources") != sources or receipt.get("input_screen") != input_receipt):
        raise ValueError("screen receipt is failed, stale, or belongs to another protocol/cohort")
    for role, current in checkpoints.items():
        if role.endswith("_s0") and receipt.get("checkpoints", {}).get(role) != current:
            raise ValueError("screen checkpoint/run correspondence differs")
    recorded_gates = decision_gates(receipt["statistics"], "screen", input_receipt["metrics"])
    if not recorded_gates["passed"] or receipt.get("gates") != recorded_gates:
        raise ValueError("recorded screen gates do not pass when recomputed")
    moments = receipt.get("moments", {})
    npz_path = Path(moments.get("path", ""))
    if not npz_path.is_file() or digest(npz_path) != moments.get("sha256"):
        raise ValueError("recorded screen moment artifact is missing or changed")
    with np.load(npz_path, allow_pickle=False) as saved:
        required = {"ids", "seeds", "arms", "modes", "chains", "moments"}
        if (not required <= set(saved.files)
                or not np.array_equal(saved["ids"], cohort.holdout_ids)
                or not np.array_equal(saved["seeds"], [0])
                or not np.array_equal(saved["arms"], ARMS)
                or not np.array_equal(saved["modes"], MODES)
                or not np.array_equal(saved["chains"], expected_chains)):
            raise ValueError("recorded screen moment identities differ")
        statistics = paired_summary(saved["moments"], expected_chains, [0])
    gates = decision_gates(statistics, "screen", input_receipt["metrics"])
    if (not gates["passed"] or gates != receipt["gates"]
            or finite_json(statistics) != receipt["statistics"]):
        raise ValueError("recorded screen statistics differ from the saved moments")
    return {"path": str(path.resolve()), "sha256": digest(path)}


@torch.no_grad()
def collect_moments(checkpoint, split, ids, device, batch=32, chunk=1000):
    model = SeqModel(ModelConfig.from_json(checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model = model.to(device=device, dtype=torch.float32).eval()
    batches = [ids[start:start + batch] for start in range(0, len(ids), batch)]
    result = []
    for x, y, _mask, p3 in Prefetcher(split, batches, depth=1, with_p=True, reuse=True):
        x, state = x.to(device, non_blocking=True), None
        totals = torch.zeros(2, len(x), 6, 2, dtype=torch.float64, device=device)
        for start in range(0, x.shape[1], chunk):
            prediction, state = model(x[:, start:start + chunk], state)
            lo, hi = max(start, WARMUP), min(start + chunk, x.shape[1])
            if lo >= hi:
                continue
            target = y[:, lo:hi].to(device, non_blocking=True)
            weights = p3[:, lo:hi].to(device, non_blocking=True)
            prediction = prediction[:, lo - start:hi - start]
            totals[0] += sequence_moments(target, prediction, weights)
            totals[1] += sequence_moments(target, prediction)
        result.append(totals.cpu().numpy())
    return np.concatenate(result, axis=1)


def finite_json(value):
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [finite_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def prepare(args):
    seq_path, chain_path = ROOT / "train/seq_ix.npy", RUNS / "probes/chain_ids_m2.npy"
    n_train = len(np.load(seq_path, mmap_mode="r", allow_pickle=False))
    cohort = load_cohort_plan(args.cohort_plan, n_train=n_train, seq_ix_path=seq_path, chain_path=chain_path)
    if not cohort.receipt["exclude_valid_chains"]:
        raise ValueError("the fixed experiment requires exclusion of all known external-split chains")
    ids, seeds = phase_selection(cohort, args.phase)
    checkpoints, receipts = load_checkpoints(cohort, seeds)
    sources = {"protocol_sha256": digest(PROTOCOL),
               "code_sha256": {name: digest(REPO / name) for name in SOURCE_FILES}}
    input_receipt = input_screen_receipt(cohort)
    screen = None
    all_chains = np.load(chain_path, allow_pickle=False)
    if args.phase == "confirm":
        screen = verify_screen_receipt(args.screen_result, cohort, receipts, sources, input_receipt,
                                       all_chains[cohort.holdout_ids])
    elif args.screen_result is not None:
        raise ValueError("--screen-result is only accepted for confirmation")
    chains = all_chains[ids]
    return cohort, ids, seeds, chains, checkpoints, receipts, sources, input_receipt, screen


def run(args):
    out = Path(args.out)
    npz_path = out.with_suffix(".npz")
    if out.suffix != ".json" or out.exists() or npz_path.exists():
        raise ValueError("--out must name new .json and sibling .npz files")
    if args.phase == "confirm" and args.screen_result is None:
        raise ValueError("confirmation requires --screen-result before any evaluation data is opened")
    prepared = prepare(args)
    cohort, ids, seeds, chains, checkpoints, receipts, sources, input_receipt, screen = prepared
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as result_file, npz_path.open("xb") as moments_file:
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.30)
        device = torch.device("cuda")
        split = Split("train", "P3")
        if split.Pa is None or split.n != cohort.receipt["n_train"]:
            raise ValueError("training data or mandatory P3 weights differ from the cohort")
        started = time.monotonic()
        moments = np.stack([np.stack([collect_moments(checkpoints[f"{arm}_s{seed}"], split, ids, device, args.batch)
                                     for arm in ARMS]) for seed in seeds])
        statistics = paired_summary(moments, chains, seeds)
        gates = decision_gates(statistics, args.phase, input_receipt["metrics"])
        np.savez_compressed(moments_file, moments=moments, ids=ids, chains=chains,
                            seeds=np.asarray(seeds), arms=np.asarray(ARMS), modes=np.asarray(["p3", "all"]))
        moments_file.flush()
        result = {"schema_version": 1, "experiment": EXPERIMENT, "phase": args.phase,
                  "passed": gates["passed"], "cohort_sha256": cohort.receipt["plan_sha256"],
                  "cohort_plan": cohort.receipt["plan_path"], "sequences": len(ids),
                  "sources": sources, "checkpoints": receipts, "input_screen": input_receipt,
                  "screen_receipt": screen, "statistics": statistics, "gates": gates,
                  "moments": {"path": str(npz_path.resolve()), "sha256": digest(npz_path)},
                  "evaluation": {"dtype": "float32", "tf32": False, "batch": args.batch,
                                 "chunk": 1000, "warmup": WARMUP, "seconds": time.monotonic() - started}}
        json.dump(finite_json(result), result_file, indent=2, allow_nan=False)
        result_file.write("\n")
    print(json.dumps({"phase": args.phase, "passed": gates["passed"], "gates": gates, "out": str(out)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("screen", "confirm"), required=True)
    parser.add_argument("--cohort-plan", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--screen-result")
    parser.add_argument("--batch", type=int, choices=(32, 64), default=32)
    args = parser.parse_args()
    if args.phase == "confirm" and not args.screen_result:
        parser.error("confirmation requires --screen-result")
    run(args)


if __name__ == "__main__":
    main()
