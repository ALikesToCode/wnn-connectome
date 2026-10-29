"""Evaluate final chunk-order models with full and teacher-unlinked paired gates."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from connectome import chunk_order_experiment as experiment
from connectome.chunk_order import epoch_batches
from connectome.chunk_order_metrics import ARMS, MODES, decision_gates, paired_summary
from connectome.data import Split
from connectome.model import ModelConfig
from scripts.input_pretrain_eval import collect_moments, finite_json


def validate_target_recipe(role, meta, cohort, sources):
    arm, seed = experiment.role_parts(role)
    args = meta.get("args", {})
    required = {"name": f"r15_order_{role}", "arm": arm, "order_arm": arm, "epochs": 6, "seed": seed,
                "batch": 128, "chunk": 1000, "lr": .002, "wd": .0001, "warmup_frac": .03, "clip": 1.,
                "amp": "none", "loss": "mse", "row_weight": 1., "row_floor": .05, "p_name": "P3",
                "no_valid_eval": True, "distill": "LA16", "distill_alpha": 1., "distill_weight": "label",
                "prefix_chunk": 1000, "pool_size": 4,
                "mem_frac": experiment.TRAINING_MEMORY_FRACTION,
                "full_prefix_refresh": arm != "base",
                "chunk_order": "round_robin4" if arm == "interleave" else "blocked"}
    inactive = ("train_on_valid", "no_train_data", "max_train", "bag_frac", "folds", "online_teacher",
                "distill_online", "distill_schedule", "freeze", "seq_weight", "seq_mixup", "event_aux", "aux",
                "feat_kd_dim", "state_replay", "aug_scale", "aug_shift", "aug_noise", "aug_group_drop",
                "dens_drop", "input_whiten", "weight_ema", "micro_batch", "dropout", "boundary_norm")
    initial = experiment.REPO / args.get("init", "")
    plan = experiment.REPO / args.get("cohort_plan", "")
    if (any(args.get(key) != value for key, value in required.items())
            or any(args.get(key) for key in inactive)
            or initial.resolve() != (experiment.role_directory(role) / "initial.pt").resolve()
            or plan.resolve() != Path(cohort.receipt["plan_path"]).resolve()
            or meta.get("n_train") != len(cohort.fit_ids)
            or meta.get("optimizer_steps") != (len(cohort.fit_ids) // 128) * 120
            or meta.get("research_cohort") != cohort.receipt or meta.get("sources") != sources
            or meta.get("config") != json.loads(ModelConfig().to_json())
            or meta.get("numerics") != {"dtype": "float32", "matmul_tf32": True, "cudnn_tf32": True,
                                        "betas": [.9, .99]}):
        raise ValueError(f"{role} does not match the fixed six-epoch chunk-order recipe")
    return initial


def validate_training_records(records, cohort, arm):
    batches = len(cohort.fit_ids) // 128
    steps, rows = batches * 20, batches * 128 * (20000 - 99)
    prefix_rows = 0 if arm == "base" else batches * 128 * 190000
    if len(records) != 6:
        raise ValueError("training requires exactly six final epoch records")
    order = []
    for epoch, record in enumerate(records):
        expected = {"epoch": epoch, "steps": steps, "optimizer_steps": steps * (epoch + 1),
                    "batches": batches, "chunks": steps, "supervised_rows": rows,
                    "target_elements": 2 * rows, "prefix_rows": prefix_rows}
        value = record.get("train_loss")
        order_hash = record.get("batch_order_sha256", "")
        if (any(record.get(key) != count for key, count in expected.items())
                or type(value) not in (int, float) or not math.isfinite(value)
                or not isinstance(order_hash, str) or len(order_hash) != 64
                or any(char not in "0123456789abcdef" for char in order_hash)
                or any(key.startswith(("valid_", "hold_")) for key in record)):
            raise ValueError("training epoch counts, loss, order or absence of reference evaluation differs")
        order.append(order_hash)
    return order


def expected_batch_order(cohort, seed):
    rng = np.random.default_rng(seed)
    return [hashlib.sha256(np.stack([np.sort(job) for job in epoch_batches(cohort.fit_ids, 128, rng)])
                          .astype("<i8").tobytes()).hexdigest() for _ in range(6)]


def load_checkpoints(cohort, seeds, sources):
    source = experiment.source_state(cohort)
    checkpoints, receipts = {}, {}
    for seed in seeds:
        initializers = experiment.make_initializers(source, seed, cohort, sources)
        expected_order = expected_batch_order(cohort, seed)
        for arm in ARMS:
            role = f"{arm}_s{seed}"
            directory = experiment.role_directory(role)
            path, meta_path, log_path = directory / "last.pt", directory / "meta.json", directory / "log.jsonl"
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            experiment.validate_checkpoint(checkpoint, cohort, "base")
            meta = json.loads(meta_path.read_text())
            initial = validate_target_recipe(role, meta, cohort, sources)
            if (checkpoint.get("order_arm") != arm or checkpoint.get("optimizer_steps") != meta["optimizer_steps"]
                    or checkpoint.get("training_meta_sha256") != experiment.digest(meta_path)):
                raise ValueError("final checkpoint does not bind its completed arm and training metadata")
            init_receipt = experiment.validate_initial_artifacts(initial, initializers[arm])
            if meta.get("initializer") != init_receipt:
                raise ValueError("training metadata binds a different initializer")
            records = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
            order = validate_training_records(records, cohort, arm)
            if order != expected_order:
                raise ValueError("epoch batch identities/order differ from the fixed fitting IDs and seed")
            for name in ("feat_mean", "feat_std", "ema_alphas"):
                if not torch.equal(checkpoint["state_dict"][name], initializers[arm]["state_dict"][name]):
                    raise ValueError("fitted feature statistics changed during training")
            checkpoints[role] = checkpoint
            receipts[role] = {"checkpoint_path": str(path.resolve()), "checkpoint_sha256": experiment.digest(path),
                              "meta_sha256": experiment.digest(meta_path), "log_sha256": experiment.digest(log_path),
                              "initializer": init_receipt}
    return checkpoints, receipts


def summarize(moments, ids, chains, seeds, n_train):
    teacher = json.loads(experiment.TEACHER_META.read_text())
    unlinked = experiment.unlinked_selection(ids, chains, n_train, teacher)
    if not unlinked.any():
        raise ValueError("teacher-unlinked reference subset is empty")
    return (paired_summary(moments, chains[ids], seeds),
            paired_summary(moments[:, :, :, unlinked], chains[ids[unlinked]], seeds), unlinked)


def verify_screen_receipt(path, cohort, checkpoints, sources, chains):
    """Require reproducible screening evidence before any reserved row-data reader."""
    if path is None:
        raise ValueError("confirmation requires an existing passed --screen-result")
    path = Path(path)
    receipt = json.loads(path.read_text())
    expected = {role: value for role, value in checkpoints.items() if role.endswith("_s0")}
    if (receipt.get("schema_version") != 1 or receipt.get("experiment") != experiment.EXPERIMENT
            or receipt.get("phase") != "screen" or receipt.get("passed") is not True
            or receipt.get("cohort_sha256") != cohort.receipt["plan_sha256"]
            or receipt.get("sources") != sources or receipt.get("checkpoints") != expected):
        raise ValueError("screen receipt is failed, stale or from another experiment")
    artifact = receipt.get("moments", {})
    npz_path = Path(artifact.get("path", ""))
    if not npz_path.is_file() or experiment.digest(npz_path) != artifact.get("sha256"):
        raise ValueError("screen moment artifact is missing or changed")
    with np.load(npz_path, allow_pickle=False) as saved:
        required = {"ids", "chains", "seeds", "arms", "modes", "moments", "unlinked_ids"}
        if (not required <= set(saved.files) or not np.array_equal(saved["ids"], cohort.holdout_ids)
                or not np.array_equal(saved["chains"], chains[cohort.holdout_ids])
                or not np.array_equal(saved["seeds"], [0]) or not np.array_equal(saved["arms"], ARMS)
                or not np.array_equal(saved["modes"], MODES)):
            raise ValueError("screen moment identities differ")
        full, unlinked, mask = summarize(saved["moments"], cohort.holdout_ids, chains, [0],
                                         cohort.receipt["n_train"])
        if not np.array_equal(saved["unlinked_ids"], cohort.holdout_ids[mask]):
            raise ValueError("screen teacher-unlinked identities differ")
    gates = decision_gates(full, "screen", unlinked)
    if (not gates["passed"] or receipt.get("gates") != gates
            or receipt.get("statistics") != finite_json(full)
            or receipt.get("unlinked_statistics") != finite_json(unlinked)):
        raise ValueError("screen statistics or gates differ from reconstructed moments")
    return {"path": str(path.resolve()), "sha256": experiment.digest(path)}


def prepare(args):
    cohort = experiment.load_fixed_cohort(args.cohort_plan)
    ids, seeds = experiment.reference_selection(cohort, args.phase)
    sources = experiment.source_receipt()
    checkpoints, receipts = load_checkpoints(cohort, seeds, sources)
    chains, _ = experiment.topology(cohort, ids, args.phase)
    screen = None
    if args.phase == "confirm":
        screen = verify_screen_receipt(args.screen_result, cohort, receipts, sources, chains)
    elif args.screen_result is not None:
        raise ValueError("screen phase does not accept --screen-result")
    return cohort, ids, seeds, sources, checkpoints, receipts, chains, screen


def run(args):
    out = Path(args.out)
    npz_path = out.with_suffix(".npz")
    if out.suffix != ".json" or out.exists() or npz_path.exists():
        raise ValueError("--out must identify new JSON and sibling NPZ artifacts")
    if args.phase == "confirm" and args.screen_result is None:
        raise ValueError("confirmation requires --screen-result before opening row data")
    torch.set_num_threads(2)
    cohort, ids, seeds, sources, checkpoints, receipts, chains, screen = prepare(args)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.30)
    split, device = Split("train", "P3"), torch.device("cuda")
    if split.Pa is None or split.n != cohort.receipt["n_train"]:
        raise ValueError("mandatory P3 data or sequence count differs")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as result_file, npz_path.open("xb") as moment_file:
        started = time.monotonic()
        moments = np.stack([np.stack([collect_moments(checkpoints[f"{arm}_s{seed}"], split, ids, device,
                                                     args.batch) for arm in ARMS]) for seed in seeds])
        full, unlinked, unlinked_mask = summarize(moments, ids, chains, seeds, split.n)
        gates = decision_gates(full, args.phase, unlinked)
        np.savez_compressed(moment_file, moments=moments, ids=ids, chains=chains[ids], seeds=np.asarray(seeds),
                            arms=np.asarray(ARMS), modes=np.asarray(MODES), unlinked_ids=ids[unlinked_mask])
        moment_file.flush()
        result = {"schema_version": 1, "experiment": experiment.EXPERIMENT, "phase": args.phase,
                  "passed": gates["passed"], "cohort_sha256": cohort.receipt["plan_sha256"],
                  "sources": sources, "checkpoints": receipts, "screen_receipt": screen,
                  "statistics": full, "unlinked_statistics": unlinked, "gates": gates,
                  "moments": {"path": str(npz_path.resolve()), "sha256": experiment.digest(npz_path)},
                  "evaluation": {"dtype": "float32", "tf32": False, "batch": args.batch, "chunk": 1000,
                                 "warmup": 99, "sequences": len(ids), "unlinked_sequences": int(unlinked_mask.sum()),
                                 "seconds": time.monotonic() - started}}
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
