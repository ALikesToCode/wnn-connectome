"""Measure omitted cross-boundary gradients on fitting sequences only.

Weights, forward states, suffix losses and denominators are fixed. Only the
retained backward prefix changes. This is not a historical Adam update replay.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from connectome.data import ROOT, WARMUP, holdout_split
from connectome.model import ModelConfig, SeqModel
from connectome.train import git_sha
from scripts.gradient_horizon_core import audit_window, gradient_difference


def fitting_indices(recipe, count):
    """Use the trainer's holdout definition; reject unsupported sampling recipes."""
    unsupported = ("bag_frac", "folds", "seq_weight", "train_on_valid", "no_train_data")
    if any(recipe.get(key) for key in unsupported):
        raise ValueError("horizon probe requires ordinary train-only sampling without bags, folds or sequence weights")
    holdout = recipe.get("holdout", 400)
    if not isinstance(holdout, int) or not 0 <= holdout < count:
        raise ValueError("invalid training holdout size")
    indices, _ = holdout_split(count, holdout, seed=0)
    maximum = recipe.get("max_train", 0)
    if not isinstance(maximum, int) or maximum < 0:
        raise ValueError("maximum fitting sequences must be nonnegative")
    return indices[:maximum] if maximum else indices


def load_inputs(checkpoint, meta_path):
    meta = json.loads(meta_path.read_text())
    recipe = meta["args"]
    if recipe["loss"] != "mse" or recipe["distill_weight"] != "label" or recipe["row_weight"] != 1:
        raise ValueError("horizon probe supports label-weighted MSE with row-weight exponent 1")
    if not recipe["distill"] or recipe.get("distill_online") or recipe.get("distill_schedule"):
        raise ValueError("horizon probe requires one cached two-channel teacher")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = ModelConfig.from_json(ck["config"])
    if cfg.rnn != "gru" or cfg.extra or cfg.head_hidden:
        raise ValueError("horizon probe requires a plain GRU with a linear head and no extra branches")
    if "config" in meta and meta["config"] != json.loads(cfg.to_json()):
        raise ValueError("checkpoint and recipe model configurations differ")
    names = {key: ROOT / "train" / f"{name}.npy" for key, name in
             {"X": "X", "Y": "Y", "P": recipe["p_name"], "teacher": recipe["distill"]}.items()}
    arrays = {key: np.load(path, mmap_mode="r") for key, path in names.items()}
    shape = arrays["X"].shape
    if (len(shape) != 3 or shape[2] != 112 or arrays["Y"].shape != (*shape[:2], 2)
            or arrays["teacher"].shape != arrays["Y"].shape or arrays["P"].shape != shape[:2]):
        raise ValueError("fitting input, label, teacher and row-weight shapes disagree")
    return cfg, ck, recipe, names, arrays


def summarize_aggregate(vectors, blocks, observations):
    mean = {h: {loss: vector / observations for loss, vector in losses.items()}
            for h, losses in vectors.items()}
    longest = str(max(map(int, mean)))
    return {"observations": observations, "reference_horizon": int(longest),
            "weighting": "equal weight per sampled noninitial suffix; not a full-population gradient",
            "horizons": {h: {
                "vs_zero": {loss: gradient_difference(mean["0"][loss], vector, blocks)
                            for loss, vector in losses.items()},
                "vs_longest": {loss: gradient_difference(vector, mean[longest][loss], blocks)
                               for loss, vector in losses.items()}}
                for h, losses in mean.items()}}, mean


def check_parity(report, prediction_tolerance=2e-6):
    predictions = [v["prediction_parity"]["max_abs"] for v in report["horizons"].values()]
    predictions.append(report["zero_repeat"]["prediction_parity"]["max_abs"])
    loss_errors = [value for row in report["horizons"].values() for value in row["loss_parity"].values()]
    loss_errors.extend(report["zero_repeat"]["loss_parity"].values())
    repeat = [value for loss in report["zero_repeat"]["gradients"].values() for value in loss.values()]
    reconstructed = [row["partition_reconstruction"] for row in report["horizons"].values()]
    return (max(predictions) <= prediction_tolerance and max(loss_errors) <= 2e-6
            and all(v["difference_norm"] <= 1e-8 + 1e-5 * v["norm_long"] for v in repeat)
            and all(v["absolute"] <= 1e-8 or (v["relative"] is not None and v["relative"] <= 2e-5)
                    for v in reconstructed))


def report_metadata(args, recipe, names, arrays, sample, windows):
    return {"git": git_sha(), "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "meta": str(args.meta), "meta_sha256": hashlib.sha256(args.meta.read_bytes()).hexdigest(),
            "recipe": recipe, "cohort": "train-fit", "sample_seed": args.seed,
            "sample_indices": sample.tolist(), "sequence_batch": args.batch, "windows": windows,
            "requested_horizons": sorted({0, *args.horizons}),
            "data": {k: {"path": str(path), "shape": list(arrays[k].shape), "dtype": str(arrays[k].dtype)}
                     for k, path in names.items()},
            "precision": "FP32 with TF32 disabled",
            "parity_tolerances": {"prediction_max_abs": 2e-6, "loss_abs": 2e-6,
                                  "repeat_gradient_abs": 1e-8, "repeat_gradient_relative": 1e-5,
                                  "partition_gradient_abs": 1e-8, "partition_gradient_relative": 2e-5},
            "limitations": ["Fitting sequences only; no validation or public score is measured.",
                            "Small sampled batches, not the actual 128-sequence historical update gradients.",
                            "The longest prefix is a reference, not full-BPTT truth for later suffixes.",
                            "Relative errors may be unstable when the reference gradient is tiny.",
                            "Frozen gradients omit Adam moments, clipping history and changing weights.",
                            "A final checkpoint alone cannot rule out earlier training effects."]}


def run_probe(args, cfg, ck, recipe, names, arrays, sample, windows):
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.type == "cuda" and args.mem_frac:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = SeqModel(cfg).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    width, sums, observations, rows, blocks = recipe["chunk"], {}, 0, [], None
    started = time.monotonic()
    for batch_index, offset in enumerate(range(0, len(sample), args.batch)):
        ids = np.sort(sample[offset:offset + args.batch])
        x = torch.from_numpy(np.array(arrays["X"][ids, :windows[-1] + width], copy=True)).to(device)
        for start in windows:
            values = {key: torch.from_numpy(np.array(arrays[key][ids, start:start + width], copy=True))
                      .to(device=device, dtype=torch.float32) for key in ("Y", "teacher", "P")}
            report, vectors, blocks = audit_window(
                model, x, values["Y"], values["teacher"], values["P"], start,
                horizons=args.horizons, alpha=recipe["distill_alpha"], floor=recipe["row_floor"],
                warmup=WARMUP, replay_step=width)
            report.update(batch_index=batch_index, sequence_indices=ids.tolist(), parity_pass=check_parity(report))
            rows.append(report)
            if start:
                observations += 1
                for h, losses in vectors.items():
                    for loss, vector in losses.items():
                        if loss not in sums.setdefault(h, {}):
                            sums[h][loss] = torch.zeros_like(vector)
                        sums[h][loss] += vector
            print(json.dumps({"batch": batch_index, "start": start, "parity_pass": report["parity_pass"],
                              "production_vs_longest": report["horizons"]["0"]["vs_longest"]["production"]["all"]}),
                  flush=True)
    aggregate, mean = summarize_aggregate(sums, blocks, observations)
    unchanged = all(torch.equal(before[k], v.detach().cpu()) for k, v in model.state_dict().items())
    if not unchanged:
        raise RuntimeError("frozen probe changed model parameters or buffers")
    report = {**report_metadata(args, recipe, names, arrays, sample, windows),
              "status": "complete" if all(r["parity_pass"] for r in rows) else "parity_failed",
              "parameters_unchanged": unchanged, "blocks": blocks,
              "batches": rows, "aggregate": aggregate, "elapsed_seconds": time.monotonic() - started}
    if device.type == "cuda":
        report["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(device)
    return report, mean


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sequences", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--windows", type=int, nargs="+", default=[0, 1000, 9000, 19000])
    ap.add_argument("--horizons", type=int, nargs="+", default=[0, 64, 256, 1000, 4000])
    ap.add_argument("--seed", type=int, default=20261029)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mem-frac", type=float, default=.3)
    args = ap.parse_args()
    vector_path = args.out.with_suffix(".vectors.npz")
    if args.out.suffix != ".json" or args.out.exists() or vector_path.exists():
        ap.error("choose new .json and companion .vectors.npz output paths")
    try:
        cfg, ck, recipe, names, arrays = load_inputs(args.checkpoint, args.meta)
        pool = fitting_indices(recipe, len(arrays["X"]))
        width, length = recipe["chunk"], arrays["X"].shape[1]
        windows = sorted(set(args.windows))
        if (args.batch < 1 or args.sequences < args.batch or args.sequences % args.batch
                or args.sequences > len(pool) or not windows or not any(windows)
                or width <= WARMUP or any(s < 0 or s % width or s + width > length for s in windows)
                or not args.horizons or min(args.horizons) < 0 or not 0 <= args.mem_frac <= 1):
            raise ValueError("use complete fitting batches, valid chunk starts including a noninitial suffix, "
                             "nonnegative horizons and a GPU cap in [0,1]")
    except (ValueError, KeyError) as exc:
        ap.error(str(exc))
    sample = np.random.default_rng(args.seed).choice(pool, args.sequences, replace=False)
    report, mean = run_probe(args, cfg, ck, recipe, names, arrays, sample, windows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with vector_path.open("xb") as stream:
        np.savez_compressed(stream, **{f"h{h}_{loss}": vector.numpy()
                                      for h, losses in mean.items() for loss, vector in losses.items()})
    report["aggregate_vectors"] = str(vector_path)
    report["aggregate_vectors_sha256"] = hashlib.sha256(vector_path.read_bytes()).hexdigest()
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": report["status"], "output": str(args.out),
                      "elapsed_seconds": report["elapsed_seconds"]}), flush=True)
    if report["status"] != "complete":
        raise RuntimeError("parity failed; report retained for diagnosis")


if __name__ == "__main__":
    main()
