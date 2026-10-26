"""Train the G1 causal CPU LightGBM teacher and measure its diversity against T12.

Reproduce from the repository root (Python 3.11 environment managed by uv):
    blade-testlock uv run python scripts/gbdt_teacher.py --threads 1

Defaults: seed 20261026, two sequence folds, 192 sampled rows per sequence,
320 trees per target/fold, 365 features. No validation tuning except the final
reported blend grid. Writes data/{train,valid}/G1.npy and runs/gbdt/report.md.
Existing run directories or prediction files are refused, never overwritten.
To repeat, provide fresh --run-dir and --output-name values. All work stays local.
"""
from __future__ import annotations

import argparse
import gc
import json
import mmap
import os
import resource
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def arguments():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "runs/gbdt")
    ap.add_argument("--report-path", type=Path, help="default: <run-dir>/report.md")
    ap.add_argument("--output-name", default="G1")
    ap.add_argument("--seed", type=int, default=20261026)
    ap.add_argument("--folds", type=int, choices=(2, 3, 4), default=2)
    ap.add_argument("--rows-per-sequence", type=int, default=192)
    ap.add_argument("--rounds", type=int, default=320)
    ap.add_argument("--threads", type=int, choices=range(1, 7), default=1)
    args = ap.parse_args()
    if not args.output_name.isidentifier() or args.rounds < 1 or args.seed < 0:
        ap.error("need a simple output identifier, positive rounds and nonnegative seed")
    for name in ("data_dir", "run_dir", "report_path"):
        if getattr(args, name) is None:
            continue
        path = getattr(args, name).resolve()
        if not path.is_relative_to(ROOT):
            ap.error(f"--{name.replace('_', '-')} must stay inside {ROOT}")
        setattr(args, name, path)
    return args


def configure_threads(threads: int) -> None:
    # Set before importing numerical libraries; explicit caps override host defaults.
    for name in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(threads)


def drop_pages(array) -> None:
    """Bound resident file pages while retaining the memmap and all persisted data."""
    if hasattr(array, "_mmap") and hasattr(array._mmap, "madvise"):
        array._mmap.madvise(mmap.MADV_DONTNEED)


def log(message: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def open_inputs(data: Path):
    import numpy as np

    arrays = {}
    for split in ("train", "valid"):
        names = ("X", "Y", "P3") if split == "train" else ("X", "Y", "M", "T12")
        arrays[split] = {name: np.load(data / split / f"{name}.npy", mmap_mode="r") for name in names}
        a = arrays[split]
        n, steps, columns = a["X"].shape
        if columns != 112 or steps <= 99 or a["Y"].shape != (n, steps, 2):
            raise ValueError(f"invalid {split} array shapes")
        if a["X"].dtype != np.float32 or a["Y"].dtype != np.float32:
            raise ValueError(f"expected float32 {split} X and Y")
        expected = {"P3": (n, steps)} if split == "train" else {"M": (n, steps), "T12": (n, steps, 2)}
        for name, shape in expected.items():
            if a[name].shape != shape:
                raise ValueError(f"invalid {split}/{name} shape")
    if arrays["train"]["X"].shape[1] != arrays["valid"]["X"].shape[1]:
        raise ValueError("train/valid sequence lengths differ")
    return arrays


def prepare_samples(train: dict, args, run: Path, folds):
    import numpy as np

    from scripts.gbdt_features import (
        causal_features,
        feature_names,
        sample_rows,
        target_weights,
    )

    n, steps, _ = train["X"].shape
    rows = np.stack([sample_rows(steps, args.rows_per_sequence, args.seed, i) for i in range(n)])
    np.save(run / "sample_rows.npy", rows)
    nf, total = len(feature_names()), rows.size
    # Keep fitting buffers and histograms comfortably inside the 20 GiB process budget.
    if total * nf * 4 > 6 * 1024**3:
        raise ValueError("sample matrix would exceed 6 GiB; lower --rows-per-sequence")
    features = np.lib.format.open_memmap(run / "sample_features.npy", "w+", np.float32, (total, nf))
    labels = np.empty((total, 2), np.float32)
    weights = np.empty((total, 2), np.float32)
    violations = 0
    post_warmup_violations = 0
    largest_exception = 0.0
    started = time.monotonic()
    for i in range(n):
        x = np.array(train["X"][i], copy=True)
        f, anchors = causal_features(x)
        y = np.array(train["Y"][i], copy=True)
        no_event = anchors[1:] == anchors[:-1]
        exceptions = np.any(y[1:] != y[:-1], axis=1) & no_event
        violations += int(exceptions.sum())
        post_warmup_violations += int(exceptions[98:].sum())
        if exceptions.any():
            largest_exception = max(largest_exception, float(np.abs(y[1:] - y[:-1])[exceptions].max()))
        r = rows[i]
        sl = slice(i * len(r), (i + 1) * len(r))
        features[sl] = f[anchors[r]]
        labels[sl] = np.clip(y[r], -2, 2)
        weights[sl] = target_weights(y[r], np.asarray(train["P3"][i, r]))
        if i % 32 == 31 or i == n - 1:
            features.flush()
            drop_pages(features)
            for a in train.values():
                drop_pages(a)
        if i % 500 == 0 or i == n - 1:
            log(f"sampled {i + 1}/{n} sequences; {time.monotonic() - started:.1f}s")
    audit = {"rows": violations, "post_warmup_rows": post_warmup_violations,
             "max_abs_target_change": largest_exception}
    log("train event-holding exceptions: " + json.dumps(audit))
    features.flush()
    np.save(run / "sample_labels.npy", labels)
    np.save(run / "sample_weights.npy", weights)
    return features, labels, weights, np.repeat(folds, args.rows_per_sequence), audit


def train_models(features, labels, weights, row_folds, args, run: Path, parameters: dict):
    import lightgbm as lgb
    import numpy as np

    from scripts.gbdt_features import feature_names

    models = []
    for fold in range(args.folds):
        take = np.flatnonzero(row_folds != fold)
        x = np.asarray(features[take], order="C")
        drop_pages(features)
        dataset = lgb.Dataset(x, label=labels[take, 0], weight=weights[take, 0],
                              feature_name=feature_names(), free_raw_data=True, params=parameters)
        dataset.construct()
        del x
        gc.collect()
        pair = []
        for target in range(2):
            dataset.set_label(labels[take, target])
            dataset.set_weight(weights[take, target])
            log(f"fit fold={fold} target={target} rows={len(take):,}")
            started = time.monotonic()

            def progress(env, fold=fold, target=target, started=started):
                if (env.iteration + 1) % 80 == 0:
                    log(f"fold={fold} target={target} trees={env.iteration + 1}; "
                        f"{time.monotonic() - started:.1f}s")

            model = lgb.train(parameters, dataset, num_boost_round=args.rounds, callbacks=[progress])
            model.save_model(str(run / f"fold_{fold}_t{target}.txt"))
            model.free_dataset()
            pair.append(model)
        models.append(pair)
        del dataset, take
        gc.collect()
    return models


def predict_sequence(x, model_pairs: list, threads: int):
    import numpy as np

    from scripts.gbdt_features import causal_features

    f, anchors = causal_features(x)
    event_rows = np.r_[0, np.flatnonzero(anchors[1:] != anchors[:-1]) + 1]
    event_features = np.asarray(f[event_rows], order="C")
    values = np.zeros((len(event_rows), 2), np.float64)
    for pair in model_pairs:
        for target, model in enumerate(pair):
            values[:, target] += model.predict(event_features, num_threads=threads) / len(model_pairs)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite tree prediction")
    inverse = np.cumsum(np.r_[True, anchors[1:] != anchors[:-1]]) - 1
    return np.clip(values[inverse], -2, 2).astype(np.float16), len(event_rows)


def write_predictions(inputs: dict, folds, models: list, args, run: Path) -> dict:
    import numpy as np

    counts = {}
    for split in ("valid", "train"):
        x = inputs[split]["X"]
        path = args.data_dir / split / f"{args.output_name}.npy"
        tmp = path.with_suffix(".npy.tmp")
        out = np.lib.format.open_memmap(tmp, "w+", np.float16, (*x.shape[:2], 2))
        written = np.zeros(len(x), bool)
        events = 0
        started = time.monotonic()
        for i in range(len(x)):
            pairs = [models[int(folds[i])]] if split == "train" else models
            pred, count = predict_sequence(np.array(x[i], copy=True), pairs, args.threads)
            out[i] = pred
            written[i] = True
            events += count
            if i % 32 == 31 or i == len(x) - 1:
                out.flush()
                drop_pages(out)
                for a in inputs[split].values():
                    drop_pages(a)
            if i % 250 == 0 or i == len(x) - 1:
                log(f"predict {split} {i + 1}/{len(x)}; {time.monotonic() - started:.1f}s")
        if not written.all():
            raise ValueError(f"incomplete {split} output")
        out.flush()
        del out
        with tmp.open("rb") as handle:
            os.fsync(handle.fileno())
        if path.exists():
            raise FileExistsError(path)
        tmp.rename(path)
        np.save(run / f"{split}_written.npy", written)
        counts[split] = {"sequences": len(x), "rows": int(np.prod(x.shape[:2])),
                         "event_rows": events, "seconds": time.monotonic() - started}
        log(f"finalized {path}")
    return counts


def main() -> None:
    args = arguments()
    configure_threads(args.threads)
    import lightgbm as lgb
    import numba
    import numpy as np
    import torch

    from scripts.gbdt_features import feature_names, sequence_folds
    from scripts.gbdt_report import evaluate, write_report

    torch.set_num_threads(args.threads)
    numba.set_num_threads(args.threads)
    started = time.monotonic()
    if args.run_dir.exists():
        raise FileExistsError(f"choose a new --run-dir: {args.run_dir}")
    if args.report_path is not None and args.report_path.exists():
        raise FileExistsError(args.report_path)
    for split in ("train", "valid"):
        for suffix in (".npy", ".npy.tmp"):
            path = args.data_dir / split / f"{args.output_name}{suffix}"
            if path.exists():
                raise FileExistsError(path)
    inputs = open_inputs(args.data_dir)
    # Validate all settings before reserving the run directory.
    if not 1 <= args.rows_per_sequence <= inputs['train']['X'].shape[1] - 99:
        raise ValueError("invalid --rows-per-sequence")
    folds = sequence_folds(len(inputs["train"]["X"]), args.folds, args.seed)
    parameters = {"objective": "regression", "metric": "None", "device_type": "cpu",
                      "learning_rate": 0.06, "num_leaves": 63, "min_data_in_leaf": 160,
                      "max_bin": 127, "lambda_l2": 2.0, "feature_fraction": 0.85,
                      "bagging_fraction": 0.85, "bagging_freq": 1, "num_threads": args.threads,
                      "seed": args.seed, "data_random_seed": args.seed, "feature_fraction_seed": args.seed,
                      "bagging_seed": args.seed, "deterministic": True, "force_col_wise": True,
                      "histogram_pool_size": 512, "verbosity": -1}
    args.run_dir.mkdir(parents=True)
    np.save(args.run_dir / "sequence_folds.npy", folds)
    (args.run_dir / "feature_names.json").write_text(json.dumps(feature_names(), indent=2))
    command = "blade-testlock uv run python scripts/gbdt_teacher.py " + shlex.join(sys.argv[1:])
    metadata = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "parameters": parameters, "command": command, "stage_seconds": {},
                "input_shapes": {s: {n: list(a.shape) for n, a in arr.items()} for s, arr in inputs.items()},
                "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                             "lightgbm": lgb.__version__, "numba": numba.__version__}}
    (args.run_dir / "config.json").write_text(json.dumps(metadata, indent=2))
    log(f"G1: {len(feature_names())} features, {args.folds} folds, {args.threads} threads")
    stage = time.monotonic()
    features, labels, weights, row_folds, audit = prepare_samples(inputs["train"], args, args.run_dir, folds)
    metadata["train_event_holding_exceptions"] = audit
    metadata["sampled_rows"] = len(labels)
    metadata["stage_seconds"]["sampling"] = time.monotonic() - stage
    stage = time.monotonic()
    models = train_models(features, labels, weights, row_folds, args, args.run_dir, parameters)
    metadata["stage_seconds"]["training"] = time.monotonic() - stage
    del features, labels, weights, row_folds
    gc.collect()
    stage = time.monotonic()
    metadata["prediction_coverage"] = write_predictions(inputs, folds, models, args, args.run_dir)
    metadata["stage_seconds"]["prediction"] = time.monotonic() - stage
    stage = time.monotonic()
    results = evaluate(args.data_dir / "valid", args.output_name)
    metadata["stage_seconds"]["evaluation"] = time.monotonic() - stage
    metadata["elapsed_seconds"] = time.monotonic() - started
    metadata["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    (args.run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (args.run_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    write_report(args.run_dir, metadata, results, args.report_path)
    log("completed: " + json.dumps(results["B"]))


if __name__ == "__main__":
    main()
