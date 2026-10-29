"""Compare fixed checkpoints on the opposite valid half and the train holdout.

Uses FP32 inference with TF32 disabled and the existing clipped weighted-Pearson
moments. --half defaults to B; no weights or thresholds are selected here.

--save-moments writes a sibling NPZ. Schema v1 uses evaluated_ids,
evaluated_chain_ids, opposite_ids, opposite_chain_ids, unlinked_mask, holdout_ids,
and holdout_chain_ids. Valid IDs and train holdout IDs are split-local. Each run
adds run000_masked, run000_all_rows and run000_holdout_p3 (then run001, etc., in
CLI order). JSON moments_artifact.runs maps run names to those keys. Moment arrays
have shape (sequences, 6, 2), ordered [w, wy, wp, wyy, wpp, wyp] and [t0, t1].
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from connectome.data import WARMUP, Split, holdout_split
from connectome.metric import _wp_from_moments, predict_split
from connectome.model import ModelConfig, SeqModel
from connectome.train import RUNS, VALID_B, git_sha
from scripts.layer_probe import bootstrap, six_moments


def moments(pred, labels, weights):
    """Bounded-memory per-sequence moments; callers exclude warmup rows."""
    pred, labels = np.asarray(pred, np.float32), np.asarray(labels, np.float32)
    weights = np.asarray(weights)
    if pred.shape != labels.shape or pred.ndim != 3 or pred.shape[-1] != 2:
        raise ValueError("predictions and labels must have matching (N,T,2) shapes")
    if weights.shape != pred.shape[:2] or not len(pred) or not pred.shape[1]:
        raise ValueError("weights must match a nonempty sequence cohort")
    out = []
    for start in range(0, len(pred), 32):
        p, y, w = pred[start:start + 32], labels[start:start + 32], weights[start:start + 32]
        if not all(np.isfinite(a).all() for a in (p, y, w)) or (w < 0).any():
            raise ValueError("finite predictions, labels and nonnegative weights required")
        out.append(six_moments(torch.from_numpy(y), torch.from_numpy(p),
                               torch.from_numpy(w.astype(np.float64))).numpy())
    return np.concatenate(out)


def summary(value):
    totals = value.sum(0)
    targets = [_wp_from_moments(totals[:, k]) for k in range(2)]
    return {"wp": float(np.mean(targets)), "t0": targets[0], "t1": targets[1]}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_half(half):
    if half not in ("A", "B"):
        raise ValueError("evaluated half must be A or B")


def checked_lineage(path, repository, half="B"):
    """Inspect initializer metadata; current hashes cannot prove historical bytes."""
    check_half(half)
    path, repository = path.resolve(), repository.resolve()
    seen, lineage = set(), []
    while True:
        if path in seen:
            raise ValueError(f"initializer cycle at {path}")
        seen.add(path)
        meta = json.loads(path.with_name("meta.json").read_text())
        args = meta["args"]
        trained = args.get("train_on_valid")
        if trained not in ("", "A" if half == "B" else "B"):
            reason = f"trained on {half}" if trained in (half, "all") else "lacks explicit valid-half provenance"
            raise ValueError(f"{path} {reason}; cannot evaluate as a held-out candidate on {half}")
        if args.get("holdout") != 400:
            raise ValueError(f"{path} does not use the fixed 400-sequence train holdout")
        if "init" not in args or not isinstance(args["init"], str):
            raise ValueError(f"{path} lacks explicit initializer provenance")
        lineage.append({"checkpoint": str(path), "current_sha256": sha256(path),
                        "meta_sha256": sha256(path.with_name("meta.json")),
                        "train_on_valid": args["train_on_valid"], "holdout": args["holdout"],
                        "init": args["init"]})
        if not args["init"]:
            return lineage
        path = (repository / args["init"]).resolve()


def load_run(name, device, half="B"):
    path = RUNS / name / "last.pt"
    lineage = checked_lineage(path, RUNS.resolve().parent, half)
    meta = json.loads(path.with_name("meta.json").read_text())
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = SeqModel(ModelConfig.from_json(ck["config"]))
    model.load_state_dict(ck["state_dict"], strict=True)
    return model.to(device).eval(), {"checkpoint": str(path), "sha256": sha256(path),
                                    "meta": meta, "initializer_lineage": lineage}


def evaluate_run(name, valid, train, indices, unlinked, holdout, p3, device, half="B", save_moments=False):
    """Return masked moments by default, or all three moment arrays when requested."""
    model, report = load_run(name, device, half)
    pred, labels, mask = predict_split(model, valid, indices, device, batch=64)
    pred, labels, mask = pred[:, WARMUP:], labels[:, WARMUP:], mask[:, WARMUP:]
    masked = moments(pred, labels, mask)
    all_rows = moments(pred, labels, np.ones(mask.shape, dtype=bool))
    report[half] = {"masked": summary(masked), "all_rows": summary(all_rows)}
    report[f"{half}_unlinked"] = {"masked": summary(masked[unlinked]),
                                  "all_rows": summary(all_rows[unlinked])}
    del pred, labels, mask
    pred, labels, _ = predict_split(model, train, holdout, device, batch=64)
    holdout_moments = moments(pred[:, WARMUP:], labels[:, WARMUP:], p3[:, WARMUP:])
    report["train_holdout_p3"] = summary(holdout_moments)
    return report, ({"masked": masked, "all_rows": all_rows, "holdout_p3": holdout_moments}
                    if save_moments else masked)


def select_cohorts(chains, n_train, n_valid, half="B"):
    """Exclude evaluated sequences whose known chains also occur in the opposite half."""
    check_half(half)
    chains, b = np.asarray(chains), np.asarray(VALID_B)
    if (chains.shape != (n_train + n_valid,) or chains.dtype.kind not in "iu" or (chains < 0).any()
            or n_train <= 400 or n_valid < 2):
        raise ValueError("complete nonnegative integer chain metadata and a fitting pool are required")
    if (b.ndim != 1 or b.dtype.kind not in "iu" or not 0 < len(b) < n_valid
            or len(np.unique(b)) != len(b) or (b < 0).any() or (b >= n_valid).any()):
        raise ValueError("invalid fixed valid-half indices")
    b = np.sort(b).astype(np.int64)
    a = np.setdiff1d(np.arange(n_valid), b)
    indices, opposite = (a, b) if half == "A" else (b, a)
    valid_chains = chains[n_train:]
    unlinked = ~np.isin(valid_chains[indices], valid_chains[opposite])
    if not unlinked.any():
        raise ValueError(f"no {half} sequences remain after opposite-half chain exclusions")
    _, holdout = holdout_split(n_train, 400, seed=0)
    holdout = np.sort(holdout)
    return {"evaluated_ids": indices, "evaluated_chain_ids": valid_chains[indices],
            "opposite_ids": opposite, "opposite_chain_ids": valid_chains[opposite],
            "unlinked_mask": unlinked, "holdout_ids": holdout, "holdout_chain_ids": chains[holdout]}


def validate_outputs(path, save_moments=False):
    path = Path(path)
    targets = (path, path.with_suffix(".npz")) if save_moments else (path,)
    if len(set(targets)) != len(targets):
        raise ValueError("JSON output and moment archive must use distinct paths")
    for target in targets:
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"refusing to overwrite {target}")


def array_hash(value):
    value = np.ascontiguousarray(value)
    header = json.dumps([list(value.shape), value.dtype.str], separators=(",", ":")).encode() + b"\n"
    return hashlib.sha256(header + value.tobytes()).hexdigest()


def write_report(path, report, arrays=None):
    """Reserve outputs exclusively and remove only files created by a failed write."""
    path = Path(path)
    validate_outputs(path, arrays is not None)
    report = dict(report)
    if arrays is not None:
        if any(value.dtype.kind not in "fiub" or not np.isfinite(value).all() for value in arrays.values()):
            raise ValueError("moment artifacts require finite numeric arrays")
        report["moments_artifact"] = {**report["moments_artifact"], "schema_version": 1,
            "path": str(path.with_suffix(".npz")), "moment_axis": ["w", "wy", "wp", "wyy", "wpp", "wyp"],
            "target_axis": ["t0", "t1"], "id_spaces": {"evaluated_ids": "valid", "opposite_ids": "valid", "holdout_ids": "train"},
            "hash_encoding": "SHA256(JSON([shape,dtype.str],compact)+newline+C-order bytes)",
            "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": array_hash(value)}
                       for key, value in arrays.items()}}
    json.dumps(report, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    created, handles = [], []
    try:
        stream = path.open("x")
        created.append(path)
        handles.append(stream)
        if arrays is not None:
            archive = path.with_suffix(".npz")
            binary = archive.open("xb")
            created.append(archive)
            handles.append(binary)
            np.savez(binary, **arrays)
            binary.close()
            report["moments_artifact"]["sha256"] = sha256(archive)
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except BaseException:
        for handle in handles:
            handle.close()
        for target in created:
            target.unlink()
        raise
    finally:
        for handle in handles:
            handle.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--half", choices=("A", "B"), default="B")
    ap.add_argument("--save-moments", action="store_true")
    args = ap.parse_args()
    if len(args.runs) < 2 or len(set(args.runs)) != len(args.runs):
        ap.error("supply distinct reference/candidate runs and a new output path")
    try:
        validate_outputs(args.out, args.save_moments)
    except (ValueError, FileExistsError) as error:
        ap.error(str(error))
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.3, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    valid, train = Split("valid"), Split("train", "P3")
    chain_path = RUNS / "probes/chain_ids_m2.npy"
    cohorts = select_cohorts(np.load(chain_path, allow_pickle=False), train.n, valid.n, args.half)
    indices, unlinked, holdout = (cohorts[key] for key in ("evaluated_ids", "unlinked_mask", "holdout_ids"))
    p3 = np.asarray(train.Pa.mm[holdout], np.float32)
    report = {"git": git_sha(), "precision": "FP32, TF32 disabled", "half": args.half, f"n_{args.half}": len(indices),
              "source_sha256": {str(path): sha256(path) for path in
                                sorted(Path("connectome").glob("*.py"))
                                + [Path(__file__), Path("scripts/layer_probe.py")]},
              f"n_unlinked_{args.half}": int(unlinked.sum()), "n_holdout": len(holdout),
              "chain_sha256": sha256(chain_path), "models": {}, "comparisons": [],
              "limitations": [f"{args.half} has prior research exposure, not a fresh independent test set.",
                              "Known chain exclusions do not remove every dependence.",
                              "P3-weighted train holdout is a proxy, not the official mask.",
                              "Initializer metadata is checked; historical init hashes were not recorded.",
                              "Current ancestor hashes do not prove historical bytes or teacher data lineage."]}
    masked, saved, run_keys = {}, dict(cohorts), {}
    for i, name in enumerate(args.runs):
        report["models"][name], values = evaluate_run(
            name, valid, train, indices, unlinked, holdout, p3, device, args.half, args.save_moments)
        masked[name] = values["masked"] if args.save_moments else values
        if args.save_moments:
            run_keys[name] = {kind: f"run{i:03d}_{kind}" for kind in values}
            saved.update({run_keys[name][kind]: value for kind, value in values.items()})
        print(json.dumps({"run": name, **{k: report["models"][name][k]
                                         for k in (args.half, f"{args.half}_unlinked", "train_holdout_p3")}}), flush=True)
    for reference, candidate in itertools.combinations(args.runs, 2):
        delta = summary(masked[candidate])["wp"] - summary(masked[reference])["wp"]
        report["comparisons"].append({"reference": reference, "candidate": candidate,
                                      f"masked_{args.half}_gain": delta,
                                      "ci95_chain": bootstrap(masked[reference], masked[candidate], cohorts["evaluated_chain_ids"])})
    if args.save_moments:
        report["moments_artifact"] = {"runs": run_keys}
    write_report(args.out, report, saved if args.save_moments else None)
    print(json.dumps({"comparisons": report["comparisons"]}), flush=True)


if __name__ == "__main__":
    main()
