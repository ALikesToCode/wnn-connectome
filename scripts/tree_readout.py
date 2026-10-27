"""A-only boosted-tree residual readout of a frozen causal recurrent model.

From the repository root:
    blade-testlock .venv/bin/python scripts/tree_readout.py

One small-batch GPU pass writes only scored, post-warmup rows to local memmaps.
Features are [clip(p), optional head input, raw current x, optional book summaries].
No event holding, future summaries, row indices, masks or labels are features.
Two fixed small configurations use a sequence-level 75/25 split within A for
weighted residual-MSE early stopping and clipped-prediction shrinkage selection.
Final trees fit all A at the selected iterations; B is evaluated only afterwards.
The existing A-fit ridge is a comparator and supplies train-only book constants,
not a model adapted to A. Everything stays local, under runs/; no runtime export.

--stage extract / --stage fit can separate the one GPU pass from CPU-only fitting.
A completed extraction can be reused, but fitted outputs are never overwritten.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import mmap
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Set before numerical imports, including when imported by tests. LightGBM alone
# gets up to four threads explicitly; BLAS and recurrent inference stay single-threaded.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import torch

from connectome.data import WARMUP, Split
from connectome.metric import _wp_from_moments
from connectome.readout import N_G, Head, book_summaries
from connectome.train import VALID_B
from scripts.readout_head import load, wp_of

SEED = 20261027
SHRINK = (0.0, 0.25, 0.5, 0.75, 1.0)
ROUNDS = 192
PATIENCE = 24
CONFIGS = (
    {"name": "depth4", "max_depth": 4, "num_leaves": 15, "min_data_in_leaf": 12000},
    {"name": "depth5", "max_depth": 5, "num_leaves": 31, "min_data_in_leaf": 24000},
)


def log(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def write_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def drop_pages(array):
    if hasattr(array, "_mmap") and hasattr(array._mmap, "madvise"):
        array._mmap.madvise(mmap.MADV_DONTNEED)


def sequence_partition(n, valid_b=VALID_B, seed=SEED):
    """Ownership is by entire sequence; B never enters fitting or selection."""
    b = np.asarray(valid_b, dtype=np.int64)
    if b.ndim != 1 or len(np.unique(b)) != len(b) or np.any((b < 0) | (b >= n)):
        raise ValueError("invalid B sequence indices")
    b = np.sort(b)
    a = np.setdiff1d(np.arange(n), b)
    if len(a) < 4 or not len(b):
        raise ValueError("need at least four A sequences and one B sequence")
    perm = np.random.default_rng(seed).permutation(a)
    stop_n = max(1, len(a) // 4)
    return {"A_train": np.sort(perm[stop_n:]), "A_stop": np.sort(perm[:stop_n]),
            "A": a, "B": b}


def rows_for_sequences(offsets, sequences):
    sequences = np.asarray(sequences, dtype=np.int64)
    if len(np.unique(sequences)) != len(sequences):
        raise ValueError("duplicate sequence ownership")
    if np.any((sequences < 0) | (sequences >= len(offsets) - 1)):
        raise ValueError("sequence out of range")
    return np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in np.sort(sequences)])


def feature_names(hidden_width=0, summaries=True):
    return (["p_clip_t0", "p_clip_t1"] + [f"head_input_{i}" for i in range(hidden_width)]
            + [f"raw_{i}" for i in range(112)]
            + ([f"book_{i}" for i in range(N_G)] if summaries else []))


def current_features(p, x, hidden=None, constants=None):
    """Only current causal quantities; masks/targets/row positions are not inputs."""
    parts = [p.clamp(-2, 2)]
    if hidden is not None:
        parts.append(hidden)
    parts.append(x)
    if constants is not None:
        parts.append(book_summaries(x, *constants))
    return torch.cat(parts, -1).float()


@torch.inference_mode()
def causal_scored_blocks(model, x, scored, *, chunk=1000, device="cpu",
                         include_hidden=True, constants=None, ridge=None):
    """Every row advances the GRU; retain only scored rows after global WARMUP.

    Yields (chunk start, selection mask, features, raw p, ridge p). Each block's
    retained rows are batch-major. Selection cannot affect the model's state.
    The hook sees the same current hidden state used by the frozen linear head.
    """
    if chunk < 1 or x.ndim != 3 or x.shape[-1] != 112 or scored.shape != x.shape[:2]:
        raise ValueError("invalid causal extraction shapes or chunk length")
    if include_hidden and (model.cfg.head_hidden or not hasattr(model, "head")):
        raise ValueError("hidden extraction requires a linear model.head")
    model.eval()
    captured = []

    def hook(_module, inputs):
        captured.append(inputs[0].detach())

    handle = model.head.register_forward_pre_hook(hook) if include_hidden else None
    state = None
    try:
        for start in range(0, x.shape[1], chunk):
            end = min(start + chunk, x.shape[1])
            xx = torch.as_tensor(x[:, start:end], dtype=torch.float32, device=device)
            captured.clear()
            p, state = model(xx, state)
            mm = np.asarray(scored[:, start:end], dtype=bool).copy()
            mm[:, :max(0, WARMUP - start)] = False
            take = torch.as_tensor(mm, device=device)
            pp, raw = p[take].float(), xx[take]
            hidden = captured[0][take] if include_hidden else None
            features = current_features(pp, raw, hidden, constants)
            rp = ridge(pp, raw).cpu().numpy() if ridge is not None else None
            yield start, mm, features.cpu().numpy(), pp.cpu().numpy(), rp
    finally:
        if handle is not None:
            handle.remove()


def residual_and_weight(y, p):
    y = np.clip(np.asarray(y, np.float32), -2, 2)
    p = np.clip(np.asarray(p, np.float32), -2, 2)
    return y - p, np.abs(y)


def corrected_prediction(p, correction, strength):
    return np.clip(np.clip(np.asarray(p, np.float32), -2, 2)
                   + strength * np.asarray(correction), -2, 2).astype(np.float32)


def row_moments(y, p):
    """The same six float64 weighted sums as readout_head.seq_moments, without padding."""
    y = np.clip(np.asarray(y, np.float32), -2, 2).astype(np.float64)
    p = np.clip(np.asarray(p, np.float32), -2, 2).astype(np.float64)
    w = np.abs(y)
    wy, wp = w * y, w * p
    return np.stack([w.sum(0), wy.sum(0), wp.sum(0), (wy * y).sum(0),
                     (wp * p).sum(0), (wy * p).sum(0)])


def score_moments(moments):
    total = moments.sum(0)
    return {"mean": wp_of(moments),
            "targets": [_wp_from_moments(total[:, target]) for target in range(2)]}


def paired_bootstrap(new, old, samples=1000, seed=11):
    if new.shape != old.shape or new.ndim != 3 or new.shape[1:] != (6, 2):
        raise ValueError("paired moments must share sequence ownership")
    rng = np.random.default_rng(seed)
    values = np.empty((samples, 3), np.float64)
    for i in range(samples):
        count = np.bincount(rng.integers(0, len(new), len(new)), minlength=len(new))
        nm = (count @ new.reshape(len(new), -1)).reshape(6, 2)
        om = (count @ old.reshape(len(old), -1)).reshape(6, 2)
        delta = [_wp_from_moments(nm[:, t]) - _wp_from_moments(om[:, t]) for t in range(2)]
        values[i] = [np.mean(delta), *delta]
    return {"samples": samples, "unit": "sequence", "seed": seed,
            "mean_ci95": np.quantile(values[:, 0], [0.025, 0.975]).tolist(),
            "target_ci95": np.quantile(values[:, 1:], [0.025, 0.975], axis=0).T.tolist()}


def parameters(threads):
    return {"objective": "regression", "metric": "l2", "learning_rate": 0.04,
            "max_bin": 63, "lambda_l2": 1000.0, "min_sum_hessian_in_leaf": 100.0,
            "feature_pre_filter": False, "deterministic": True, "force_col_wise": True,
            "seed": SEED, "num_threads": threads, "verbosity": -1}


def extract(args, run):
    if (run / "features.npy").exists() or (run / "extraction.json").exists():
        raise FileExistsError("extraction exists; use --stage fit to reuse a completed cache")
    started = time.monotonic()
    device = torch.device(args.device)
    gpu = {}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        if free < 3 * 1024**3:
            raise RuntimeError("less than 3 GiB free VRAM; leave the active workers alone")
        torch.cuda.set_per_process_memory_fraction(0.1)
        torch.cuda.reset_peak_memory_stats()
        gpu.update(free_before_bytes=free, total_bytes=total, memory_fraction=0.1)
    valid = Split("valid")
    ownership = sequence_partition(valid.n)
    model = load(args.base, device).eval().requires_grad_(False)
    ridge = Head.load(args.ridge, device)
    constants = tuple(ridge.t[k] for k in ("xmean", "xstd", "signs"))
    hidden_width = model.head.in_features if args.hidden else 0
    names = feature_names(hidden_width, args.summaries)
    counts = np.asarray(valid.M[:, WARMUP:].sum(1), np.int64)
    offsets = np.r_[0, np.cumsum(counts)]
    np.save(run / "offsets.npy", offsets)
    np.save(run / "seq_ix.npy", valid.seq_ix)
    shapes = {"features": (int(offsets[-1]), len(names)),
              "labels": (int(offsets[-1]), 2), "base": (int(offsets[-1]), 2),
              "ridge": (int(offsets[-1]), 2)}
    arrays = {name: np.lib.format.open_memmap(run / f"{name}.npy", "w+", np.float32, shape)
              for name, shape in shapes.items()}
    written = np.zeros(valid.n, np.int64)
    for first in range(0, valid.n, args.batch):
        indices = np.arange(first, min(first + args.batch, valid.n))
        x, y, m = valid.batch(indices)
        for start, mm, features, p, rp in causal_scored_blocks(
                model, x, m, chunk=args.chunk, device=device, include_hidden=args.hidden,
                constants=constants if args.summaries else None, ridge=ridge):
            pos = 0
            for local, seq in enumerate(indices):
                count = int(mm[local].sum())
                sl = slice(offsets[seq] + written[seq], offsets[seq] + written[seq] + count)
                src = slice(pos, pos + count)
                arrays["features"][sl] = features[src]
                arrays["base"][sl] = p[src]
                arrays["ridge"][sl] = rp[src]
                arrays["labels"][sl] = np.clip(y[local, start:start + mm.shape[1]][mm[local]], -2, 2)
                written[seq] += count
                pos += count
        for array in arrays.values():
            array.flush()
            drop_pages(array)
        if first % 64 == 0 or first + args.batch >= valid.n:
            log(f"extracted {first + len(indices)}/{valid.n} sequences; "
                f"{time.monotonic() - started:.1f}s; RSS peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GiB")
    if not np.array_equal(written, counts):
        raise RuntimeError("incomplete scored-row extraction")
    if device.type == "cuda":
        gpu.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved())
    manifest = {"base": str(args.base), "base_sha256": sha256(args.base),
                "ridge": str(args.ridge), "ridge_sha256": sha256(args.ridge),
                "features": names, "hidden": args.hidden, "summaries": args.summaries,
                "batch": args.batch, "chunk": args.chunk, "device": str(device), "gpu": gpu,
                "sequences": valid.n, "scored_rows": int(offsets[-1]), "warmup": WARMUP,
                "feature_bytes": int(np.prod(shapes["features"])) * 4,
                "ownership": {k: v.tolist() for k, v in ownership.items()},
                "seconds": time.monotonic() - started, "numpy": np.__version__, "torch": torch.__version__}
    write_json(run / "extraction.json", manifest)
    del model, ridge, arrays, valid
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return manifest


def make_dataset(features, labels, p, rows, params, names, reference=None):
    import lightgbm as lgb

    residual, weight = residual_and_weight(labels[rows], p[rows])
    raw = np.asarray(features[rows], order="C")
    drop_pages(features)
    dataset = lgb.Dataset(raw, label=residual[:, 0], weight=weight[:, 0],
                          params=params, reference=reference, feature_name=names, free_raw_data=True)
    dataset.construct()
    del raw
    gc.collect()
    return dataset, residual, weight


def choose_readouts(features, labels, p, offsets, ownership, args, run, names):
    import lightgbm as lgb

    params = parameters(args.threads)
    train_rows = rows_for_sequences(offsets, ownership["A_train"])
    stop_rows = rows_for_sequences(offsets, ownership["A_stop"])
    fit, residual, weight = make_dataset(features, labels, p, train_rows, params, names)
    stop, stop_residual, stop_weight = make_dataset(features, labels, p, stop_rows, params, names, fit)
    stop_y, stop_p = labels[stop_rows], p[stop_rows]
    stop_x = np.asarray(features[stop_rows], order="C")
    drop_pages(features)
    chosen, trials = [], []
    for target in range(2):
        fit.set_label(residual[:, target]).set_weight(weight[:, target])
        stop.set_label(stop_residual[:, target]).set_weight(stop_weight[:, target])
        best = None
        for cfg in CONFIGS:
            started = time.monotonic()
            trial_params = params | {k: v for k, v in cfg.items() if k != "name"}
            log(f"A-only selection target={target} config={cfg['name']} train_rows={len(train_rows):,}")
            model = lgb.train(trial_params, fit, num_boost_round=ROUNDS,
                              valid_sets=[stop], valid_names=["A_stop"], callbacks=[
                                  lgb.early_stopping(PATIENCE, verbose=False), lgb.log_evaluation(48)])
            correction = model.predict(stop_x, num_iteration=model.best_iteration, num_threads=args.threads)
            records = []
            for strength in SHRINK:
                adjusted = corrected_prediction(stop_p[:, target], correction, strength)
                error = (adjusted.astype(np.float64) - stop_y[:, target]) ** 2
                sse = float(np.sum(stop_weight[:, target] * error))
                records.append({"strength": strength, "weighted_sse": sse})
            selected = min(records, key=lambda item: item["weighted_sse"])
            trial = {"target": target, "config": cfg, "iterations": model.best_iteration,
                     "strength": selected["strength"], "weighted_sse": selected["weighted_sse"],
                     "shrinkage_trials": records, "seconds": time.monotonic() - started}
            trials.append(trial)
            if best is None or trial["weighted_sse"] < best["weighted_sse"]:
                best = trial
            log(f"selected candidate t{target} {cfg['name']}: {trial['iterations']} trees, "
                f"strength {trial['strength']}; {trial['seconds']:.1f}s")
            model.free_dataset()
        chosen.append(best)
    selection = {"selection_criterion": "A_stop weighted squared error of clipped final predictions",
                 "early_stopping": "A_stop weighted residual l2", "seed": SEED,
                 "rounds_cap": ROUNDS, "patience": PATIENCE, "shrinkage_grid": SHRINK,
                 "configs": CONFIGS, "parameters": params, "chosen": chosen, "trials": trials,
                 "train_rows": len(train_rows), "stop_rows": len(stop_rows)}
    write_json(run / "selection.json", selection)
    del fit, stop, stop_x
    gc.collect()
    return selection


def fit_final(features, labels, p, offsets, ownership, selection, args, run, names):
    import lightgbm as lgb

    rows = rows_for_sequences(offsets, ownership["A"])
    params = parameters(args.threads)
    dataset, residual, weight = make_dataset(features, labels, p, rows, params, names)
    models, sizes = [], []
    for target, choice in enumerate(selection["chosen"]):
        dataset.set_label(residual[:, target]).set_weight(weight[:, target])
        config = {k: v for k, v in choice["config"].items() if k != "name"}
        log(f"final all-A fit target={target}, {choice['iterations']} trees, rows={len(rows):,}")
        model = lgb.train(params | config, dataset, num_boost_round=choice["iterations"],
                          callbacks=[lgb.log_evaluation(48)])
        path = run / f"head_t{target}.txt"
        if path.exists():
            raise FileExistsError(path)
        model.save_model(str(path))
        info = model.dump_model()["tree_info"]
        leaves = sum(tree["num_leaves"] for tree in info)
        sizes.append({"target": target, "trees": len(info), "leaves": leaves,
                      "nodes": 2 * leaves - len(info), "model_bytes": path.stat().st_size})
        model.free_dataset()
        models.append(model)
    del dataset
    gc.collect()
    return models, sizes


def evaluate_b(features, labels, p, ridge, offsets, ownership, selection, models, args, run):
    # This is the only use of B labels for a score, after choices and heads are persisted.
    moments = {name: [] for name in ("base", "ridge", "tree")}
    nrows = int(sum(offsets[i + 1] - offsets[i] for i in ownership["B"]))
    predictions = np.lib.format.open_memmap(run / "B_tree.npy", "w+", np.float32, (nrows, 2))
    pos = 0
    started = time.monotonic()
    for seq in ownership["B"]:
        sl = slice(offsets[seq], offsets[seq + 1])
        yy, pp = labels[sl], p[sl]
        xx = np.asarray(features[sl], order="C")
        out = np.empty_like(pp)
        for target, model in enumerate(models):
            correction = model.predict(xx, num_threads=args.threads)
            out[:, target] = corrected_prediction(pp[:, target], correction,
                                                  selection["chosen"][target]["strength"])
        predictions[pos:pos + len(out)] = out
        pos += len(out)
        for name, pred in (("base", pp), ("ridge", ridge[sl]), ("tree", out)):
            moments[name].append(row_moments(yy, pred))
    predictions.flush()
    for array in (features, labels, p, ridge, predictions):
        drop_pages(array)
    moments = {name: np.stack(value) for name, value in moments.items()}
    np.savez(run / "B_sequence_moments.npz", **moments, sequence_indices=ownership["B"])
    scores = {name: score_moments(value) for name, value in moments.items()}
    deltas = {}
    for baseline in ("base", "ridge"):
        delta = scores["tree"]["mean"] - scores[baseline]["mean"]
        deltas[f"tree_minus_{baseline}"] = {"mean": delta,
            "targets": (np.array(scores["tree"]["targets"]) - scores[baseline]["targets"]).tolist(),
            **paired_bootstrap(moments["tree"], moments[baseline], args.bootstrap)}
    return {"scores": scores, "deltas": deltas, "rows": nrows,
            "sequences": len(ownership["B"]), "seconds": time.monotonic() - started}


def fit(args, run, manifest):
    import lightgbm as lgb

    if any((run / name).exists() for name in ("selection.json", "head_t0.txt", "head_t1.txt", "report.json")):
        raise FileExistsError("fit artifacts already exist; refusing to repeat B evaluation or overwrite heads")
    if manifest["base_sha256"] != sha256(args.base) or manifest["ridge_sha256"] != sha256(args.ridge):
        raise ValueError("cache checkpoint provenance mismatch")
    started = time.monotonic()
    ownership = {key: np.array(value, np.int64) for key, value in manifest["ownership"].items()}
    expected = sequence_partition(manifest["sequences"])
    if any(not np.array_equal(ownership[key], expected[key]) for key in expected):
        raise ValueError("cache sequence ownership mismatch")
    arrays = {name: np.load(run / f"{name}.npy", mmap_mode="r")
              for name in ("features", "labels", "base", "ridge", "offsets")}
    features, y, p, offsets = (arrays[name] for name in ("features", "labels", "base", "offsets"))
    selection = choose_readouts(features, y, p, offsets, ownership, args, run, manifest["features"])
    models, sizes = fit_final(features, y, p, offsets, ownership, selection, args, run, manifest["features"])
    result = evaluate_b(features, y, p, arrays["ridge"], offsets, ownership, selection, models, args, run)
    report = {"backbone": manifest["base"], "ridge": manifest["ridge"], "extraction": manifest,
              "selection": selection, "B": result, "head_sizes": sizes,
              "fit_and_evaluate_seconds": time.monotonic() - started,
              "total_seconds": manifest["seconds"] + time.monotonic() - started,
              "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "lightgbm": lgb.__version__, "threads": args.threads,
              "B_caveat": "Research holdout repeatedly reused in earlier research; not a fresh test set."}
    write_json(run / "report.json", report)
    log(json.dumps({"B": result, "head_sizes": sizes, "total_seconds": report["total_seconds"],
                    "peak_rss_GiB": report["peak_rss_bytes"] / 2**30}, indent=2))
    return report


def arguments():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=ROOT / "runs/gru128_la16a1_e6/best.pt")
    ap.add_argument("--ridge", type=Path, default=ROOT / "runs/heads/grula16e6_A.npz")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "runs/tree_readout/grula16e6_A")
    ap.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    ap.add_argument("--batch", type=int, choices=range(1, 9), default=4)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--hidden", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--summaries", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--stage", choices=("all", "extract", "fit"), default="all")
    args = ap.parse_args()
    if not 1 <= args.chunk <= 1000 or args.bootstrap < 1:
        ap.error("chunk must be 1..1000 and bootstrap must be positive")
    for name in ("base", "ridge", "run_dir"):
        path = getattr(args, name).resolve()
        if not path.is_relative_to(ROOT / "runs"):
            ap.error(f"--{name.replace('_', '-')} must stay under runs/")
        setattr(args, name, path)
    return args


def main():
    args = arguments()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    # Persist the complete preregistration before any feature extraction or fitting.
    plan_path = args.run_dir / "preregistration.json"
    if args.stage != "fit":
        write_json(plan_path, {"configs": CONFIGS, "parameters": parameters(args.threads),
                              "rounds": ROUNDS, "patience": PATIENCE, "shrinkage": SHRINK,
                              "sequence_seed": SEED, "hidden": args.hidden, "summaries": args.summaries,
                              "command": sys.argv})
        manifest = extract(args, args.run_dir)
    else:
        manifest = json.loads((args.run_dir / "extraction.json").read_text())
    if args.stage != "extract":
        fit(args, args.run_dir, manifest)


if __name__ == "__main__":
    main()
