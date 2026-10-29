"""Fitting-only frozen-gradient audit of chunk versus population normalization."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from connectome.data import WARMUP, _Array
from connectome.model import SeqModel
from connectome.train import git_sha
from scripts.gradient_horizon import fitting_indices, load_inputs
from scripts.loss_normalizer_core import audit
from scripts.loss_normalizer_summary import (
    bootstrap_ranges,
    cohort_summaries,
    screening_decision,
)


def population_mass(y, p3, pool, width, batch, floor, warmup=WARMUP):
    """Exact fitting-population weights; float32 products, float64 accumulation."""
    if (y.ndim != 3 or y.shape[-1] != 2 or p3.shape != y.shape[:2] or width <= warmup
            or y.shape[1] % width or batch < 1 or len(pool) < batch):
        raise ValueError("use complete chunks with post-warmup rows and a nonempty fitting population")
    mass = np.zeros((len(pool), y.shape[1] // width, 2), dtype=np.float64)
    for offset in range(0, len(pool), batch):
        ids = pool[offset:offset + batch]
        labels = np.array(y[ids], dtype=np.float32)
        probability = np.array(p3[ids], dtype=np.float32)
        if (not np.isfinite(labels).all() or not np.isfinite(probability).all()
                or np.any(probability < 0) or np.any(probability > 1)):
            raise ValueError("population labels/probabilities must be finite with probabilities in [0,1]")
        weights = np.abs(np.clip(labels, -2, 2)) * (probability[..., None] + np.float32(floor))
        weights[:, :warmup] = 0
        mass[offset:offset + len(ids)] = weights.reshape(len(ids), -1, width, 2).sum(2, dtype=np.float64)
    fixed = batch * mass.sum((0, 1)) / len(pool) / mass.shape[1]
    if not np.isfinite(fixed).all() or np.any(fixed <= 0):
        raise ValueError("each target needs positive finite fitting-population mass")
    return fixed, mass


def epoch_batches(pool, batch, seed):
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(pool)
    jobs = [permutation[i:i + batch] for i in range(0, len(pool) - batch + 1, batch)]
    return [np.sort(jobs[i]) for i in rng.permutation(len(jobs))]


def check_controls(report):
    checks = [*report["reconstruction"].values(), report["repeat_local"]]
    return all(check["loss_abs"] <= 2e-6 and all(
        value["difference_norm"] <= 1e-7 + 2e-5 * value["norm_long"]
        for value in check["gradients"].values()) for check in checks)


def read_batch(readers, ids):
    arrays = {}
    for name, reader in readers.items():
        array = np.empty((len(ids), *reader.shape[1:]), dtype=reader.dtype)
        reader.read_into(array, ids)
        arrays[name] = array
    return arrays


def run_batches(model, names, jobs, recipe, fixed, device):
    readers = {key: _Array(path, drop_cache=key == "X") for key, path in names.items()}
    rows, vectors, blocks, repeats = [], {"local": [], "fixed": []}, None, {}
    try:
        for batch_index, ids in enumerate(jobs):
            arrays = read_batch(readers, ids)
            state, sums, count = None, {}, 0
            width = recipe["chunk"]
            for start in range(0, arrays["X"].shape[1], width):
                tensors = {key: torch.from_numpy(value[:, start:start + width].copy()).to(device=device,
                           dtype=torch.float32) for key, value in arrays.items()}
                row, gradients, blocks, state = audit(
                    model, tensors["X"], tensors["Y"], tensors["teacher"], tensors["P"], fixed,
                    state=state, alpha=recipe["distill_alpha"], floor=recipe["row_floor"],
                    lo=max(0, WARMUP - start))
                row.update(batch_index=batch_index, start=start, parity_pass=check_controls(row))
                rows.append(row)
                for name, vector in gradients.items():
                    sums[name] = sums.get(name, np.zeros(vector.numel(), np.float64)) + vector.numpy()
                for block, error in row["repeat_local"]["gradients"].items():
                    repeats[block] = max(repeats.get(block, 0.), error["difference_norm"])
                count += 1
            for name, values in vectors.items():
                values.append(sums[name] / count)
            print(json.dumps({"batch": batch_index, "chunks": count,
                              "parity_pass": all(r["parity_pass"] for r in rows if r["batch_index"] == batch_index)}),
                  flush=True)
    finally:
        for reader in readers.values():
            os.close(reader.fd)
    return rows, {key: np.stack(value) for key, value in vectors.items()}, blocks, repeats


def run(args, cfg, ck, recipe, names, arrays, pool, jobs):
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.type == "cuda" and args.mem_frac:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.monotonic()
    fixed, mass = population_mass(arrays["Y"], arrays["P"], pool, recipe["chunk"],
                                  recipe["batch"], recipe["row_floor"])
    model = SeqModel(cfg).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    before = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    rows, vectors, blocks, repeats = run_batches(model, names, jobs, recipe, fixed, device)
    unchanged = all(torch.equal(before[key], value.detach().cpu()) for key, value in model.state_dict().items())
    if not unchanged:
        raise RuntimeError("frozen audit mutated model parameters or buffers")
    cohorts = cohort_summaries(vectors["local"], vectors["fixed"], blocks)
    controls = all(row["parity_pass"] for row in rows)
    gate = screening_decision(cohorts, repeats) if controls else {"screen_pass": False, "reason": "invalid controls"}
    report = {"git": git_sha(), "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint),
              "meta": str(args.meta), "meta_sha256": sha256(args.meta), "recipe": recipe,
              "status": "complete" if controls else "parity_failed", "cohort": "train-fit",
              "precision": "FP32 with TF32 disabled; signed vectors and population sums in float64",
              "parameters_unchanged": unchanged, "fixed_denominator": fixed.tolist(),
              "population_sequences": len(pool), "population_weight_sums": mass.sum((0, 1)).tolist(),
              "population_indices_sha256": hashlib.sha256(pool.tobytes()).hexdigest(),
              "batch_indices": [job.tolist() for job in jobs], "blocks": blocks, "batches": rows,
              "cohorts": cohorts, "largest_repeat_errors": repeats, "screen": gate,
              "bootstrap": bootstrap_ranges(vectors["local"], vectors["fixed"], blocks),
              "data": {key: {"path": str(path), "shape": list(arrays[key].shape),
                              "dtype": str(arrays[key].dtype), "size": path.stat().st_size,
                              "mtime_ns": path.stat().st_mtime_ns} for key, path in names.items()},
              "limitations": ["No validation data or optimizer updates; final weights cannot rescue the early gate.",
                              "Eight sampled sequence batches do not establish population gradient bias.",
                              "Frozen current-weight states do not reconstruct historical AdamW updates.",
                              "Numerical and gradient evidence is not a score improvement."],
              "elapsed_seconds": time.monotonic() - started}
    if device.type == "cuda":
        report["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(device)
    report["bootstrap"]["unit"] = f"whole {recipe['batch']}-sequence batch"
    return report, vectors


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "meta", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mem-frac", type=float, default=.3)
    args = parser.parse_args()
    vector_path = args.out.with_suffix(".vectors.npz")
    if args.out.suffix != ".json" or args.out.exists() or vector_path.exists():
        parser.error("choose new .json and companion .vectors.npz paths")
    try:
        cfg, ck, recipe, names, arrays = load_inputs(args.checkpoint, args.meta)
        pool = fitting_indices(recipe, len(arrays["X"]))
        jobs = epoch_batches(pool, recipe["batch"], recipe["seed"])
        if (args.batches < 4 or args.batches % 2 or args.batches > len(jobs)
                or not 0 <= args.mem_frac <= 1):
            raise ValueError("use an even number of at least four complete fitting batches and a GPU cap in [0,1]")
    except (ValueError, KeyError) as error:
        parser.error(str(error))
    report, vectors = run(args, cfg, ck, recipe, names, arrays, pool, jobs[:args.batches])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with vector_path.open("xb") as stream:
        np.savez_compressed(stream, **vectors)
    report.update(vectors_path=str(vector_path), vectors_sha256=sha256(vector_path))
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": report["status"], "screen": report["screen"], "output": str(args.out)}), flush=True)
    if report["status"] != "complete":
        raise RuntimeError("parity failed; report and vectors retained")


if __name__ == "__main__":
    main()
