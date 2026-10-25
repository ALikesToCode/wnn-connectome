"""Score a private export row by row against an fp32 export on valid memmaps."""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from connectome.metric import score


def predict(directory, features, start, seqs):
    directory = Path(directory).resolve()
    spec = importlib.util.spec_from_file_location(
        "accuracy_solution", directory / "solution.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    engine = module.PredictionModel().engine
    result = np.empty((seqs, features.shape[1], 2), np.float32)
    for index in range(seqs):
        for step, row in enumerate(features[start + index]):
            engine.advance(row, step == 0, *engine.args)
            result[index, step] = engine.output
    if not np.isfinite(result).all():
        raise ValueError(f"nonfinite predictions: {directory}")
    return result


def check(reference, candidates, dataset, seqs, start=0):
    dataset = Path(dataset)
    x, y, mask = [
        np.load(dataset / f"{name}.npy", mmap_mode="r") for name in ("X", "Y", "M")
    ]
    if seqs < 1 or start < 0 or start + seqs > len(x):
        raise ValueError("requested sequence range is outside validation data")
    if x.shape[:2] != y.shape[:2] or mask.shape != x.shape[:2] or y.shape[2] != 2:
        raise ValueError("incompatible validation memmap shapes")
    labels, selected = y[start : start + seqs], mask[start : start + seqs]
    selected = selected & (np.arange(x.shape[1]) >= 99)
    if not selected.any():
        raise ValueError("no scored rows in requested sequences")
    expected = predict(reference, x, start, seqs)
    base = score(expected, labels, selected)
    reports = []
    for directory in [reference, *candidates]:
        actual = (
            expected
            if Path(directory) == Path(reference)
            else predict(directory, x, start, seqs)
        )
        metrics = score(actual, labels, selected)
        delta = metrics["wp_mask"] - base["wp_mask"]
        config = json.loads((Path(directory) / "config.json").read_text())
        report = {
            "directory": str(directory),
            "dtype": config.get("weights_dtype", "fp32"),
            "start": start,
            "seqs": seqs,
            "scored_rows": int(selected.sum()),
            "metrics": metrics,
            "score_delta": delta,
            "max_abs_difference": float(np.max(np.abs(actual - expected))),
            "max_abs_difference_scored": float(
                np.max(np.abs(actual[selected] - expected[selected]))
            ),
            "acceptable": abs(delta) <= 0.0002,
        }
        reports.append(report)
        print(json.dumps(report), flush=True)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="fp32 submission directory")
    parser.add_argument("candidates", nargs="*", type=Path)
    parser.add_argument("--dataset", default="data/valid", type=Path)
    parser.add_argument("--seqs", default=30, type=int)
    parser.add_argument("--start", default=0, type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out and args.out.exists():
        raise FileExistsError(args.out)
    config = json.loads((args.reference / "config.json").read_text())
    if config.get("weights_dtype", "fp32") != "fp32":
        raise ValueError("reference must be an fp32 export")
    reports = check(
        args.reference, args.candidates, args.dataset, args.seqs, args.start
    )
    if args.out:
        args.out.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
