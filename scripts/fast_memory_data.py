"""Freeze R13 chain/window selections and build caches only after feasibility passes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from connectome.data import ROOT, WARMUP, Prefetcher, Split, T
from connectome.model import ModelConfig, SeqModel
from connectome.research_cohort import load_cohort_plan

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
PROTOCOL = REPO / "RESEARCH_20261029_FAST_MEMORY.md"
BASE = RUNS / "gru128_ens6_e6/last.pt"
ROLES = ("fit0", "eval0", "fit1", "eval1")
WINDOW = 512
COHORT_SEED = 2026102913
WINDOW_SEED = 2026102914
SOURCE_FILES = ("scripts/fast_memory_data.py", "connectome/research_cohort.py",
                "connectome/data.py", "connectome/model.py")
ARRAYS = {"features": (np.float32, (WINDOW, 224)), "base": (np.float32, (WINDOW, 2)),
          "y": (np.float32, (WINDOW, 2)), "p3": (np.float32, (WINDOW,)),
          "mask": (np.bool_, (WINDOW,)), "ids": (np.int64, ()), "starts": (np.int64, ())}


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def source_hashes():
    return {name: digest(REPO / name) for name in SOURCE_FILES}


def select_cohorts(fit_ids, chains, size=256, seed=COHORT_SEED):
    """Greedy whole-chain assignment; skipped chains remain available to later roles."""
    fit_ids, chains = np.asarray(fit_ids), np.asarray(chains)
    if (fit_ids.ndim != 1 or fit_ids.dtype.kind not in "iu" or not len(fit_ids)
            or (np.diff(fit_ids) <= 0).any() or (fit_ids < 0).any()
            or chains.ndim != 1 or chains.dtype.kind not in "iu" or (chains < 0).any()
            or (fit_ids >= len(chains)).any() or type(size) is not int or size < 1):
        raise ValueError("sorted unique fitting IDs, integer chains and positive cohort size required")
    groups = {int(chain): fit_ids[chains[fit_ids] == chain] for chain in np.unique(chains[fit_ids])}
    remaining = np.random.default_rng(seed).permutation(list(groups)).tolist()
    selected = {}
    for role in ROLES:
        members, unused, count = [], [], 0
        for chain in remaining:
            group = groups[chain]
            if len(group) <= size - count:
                members.append(group)
                count += len(group)
            else:
                unused.append(chain)
        if count != size:
            raise ValueError(f"whole fitting chains cannot fill {role} with exactly {size} sequences")
        selected[role] = np.sort(np.concatenate(members))
        remaining = unused
    return selected


def window_starts(role_index, row_id):
    if type(role_index) is not int or not 0 <= role_index < len(ROLES) or int(row_id) < 0:
        raise ValueError("valid cohort index and nonnegative train-row ID required")
    count = 4 if ROLES[role_index].startswith("fit") else 16
    rng = np.random.default_rng(np.random.SeedSequence([WINDOW_SEED, role_index, int(row_id)]))
    return np.sort(rng.choice(np.arange(0, T, WINDOW), count, replace=False))


def build_plan(parent_path):
    seq_path, chain_path = ROOT / "train/seq_ix.npy", RUNS / "probes/chain_ids_m2.npy"
    n_train = len(np.load(seq_path, mmap_mode="r", allow_pickle=False))
    cohort = load_cohort_plan(parent_path, n_train=n_train, seq_ix_path=seq_path, chain_path=chain_path)
    if not cohort.receipt["exclude_valid_chains"]:
        raise ValueError("R13 requires the parent cohort's complete valid-chain exclusion")
    chains = np.load(chain_path, allow_pickle=False)
    selection = select_cohorts(cohort.fit_ids, chains)
    roles = {}
    for index, role in enumerate(ROLES):
        ids = selection[role]
        starts = [window_starts(index, int(row)).tolist() for row in ids]
        roles[role] = {"ids": ids.tolist(), "chains": chains[ids].tolist(), "starts": starts,
                       "inclusion_weight": len(range(0, T, WINDOW)) / len(starts[0])}
    return {"schema_version": 1, "experiment": "r13_fast_memory",
            "parent_cohort": {"path": str(Path(parent_path).resolve()), "sha256": digest(parent_path),
                              "receipt": cohort.receipt},
            "protocol_sha256": digest(PROTOCOL), "source_sha256": source_hashes(),
            "cohort_seed": COHORT_SEED, "window_seed": WINDOW_SEED,
            "window_rows": WINDOW, "sequence_rows": T, "warmup": WARMUP, "roles": roles}


def write_plan(path, parent_path):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refuse existing plan: {path}")
    plan = build_plan(parent_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as output:
        json.dump(plan, output, indent=2, allow_nan=False)
        output.write("\n")
    return plan


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    if (not isinstance(plan, dict) or plan.get("schema_version") != 1
            or plan.get("experiment") != "r13_fast_memory"):
        raise ValueError("unknown R13 planning manifest")
    try:
        expected = build_plan(plan["parent_cohort"]["path"])
    except (KeyError, TypeError) as error:
        raise ValueError("manifest has no verified parent cohort") from error
    if plan != expected:
        raise ValueError("manifest differs from the frozen topology, windows, source or protocol")
    return plan


def require_benchmark(path):
    """Reject unknown/failed/stale receipts before any model or row-data reader."""
    receipt = json.loads(Path(path).read_text())
    if (not isinstance(receipt, dict) or receipt.get("schema_version") != 1
            or receipt.get("experiment") != "r13_fast_memory" or receipt.get("phase") != "feasibility"
            or receipt.get("passed") is not True):
        raise ValueError("a recognized passed R13 feasibility benchmark is required")
    if receipt.get("protocol_sha256") != digest(PROTOCOL):
        raise ValueError("benchmark protocol hash differs")
    sources = receipt.get("source_sha256", {})
    required = ("connectome/fast_memory.py", "connectome/fast_memory_cpu.py", "scripts/fast_memory_bench.py",
                "connectome/engine.py")
    if any(sources.get(name) != digest(REPO / name) for name in required):
        raise ValueError("benchmark source hashes differ")
    gates = receipt.get("gates", {})
    if not isinstance(gates, dict) or not gates or any(value is not True for value in gates.values()):
        raise ValueError("benchmark does not pass every fixed feasibility gate")
    if receipt.get("repeats") != 5 or type(receipt.get("rows_per_repeat")) is not int or receipt["rows_per_repeat"] < 20_000:
        raise ValueError("benchmark must retain five repeats of at least 20000 rows")
    for mode in ("delta", "hebbian"):
        parity = receipt.get("parity", {}).get(mode, {})
        bounds = [parity.get(key) for key in ("max_abs", "wrapper_max_abs")]
        if (any(parity.get(key) is not True for key in
                ("passed", "causal_prefix", "sequence_reset", "periodic_reset_parity"))
                or parity.get("tolerance") != 1e-5
                or any(type(value) not in (int, float) or not np.isfinite(value) or not 0 <= value <= 1e-5
                       for value in bounds)):
            raise ValueError("benchmark lacks passing parity for both inference modes")
        verify_timings(receipt.get("timing", {}).get(mode, {}))
    return {"path": str(Path(path).resolve()), "sha256": digest(path)}


def verify_timings(timing):
    values = [np.asarray(timing.get(key, []), np.float64)
              for key in ("baseline_us", "combined_us", "paired_extra_us")]
    if (any(value.shape != (5,) or not np.isfinite(value).all() for value in values)
            or (values[0] <= 0).any() or (values[1] <= 0).any()
            or not np.allclose(values[1] - values[0], values[2], rtol=1e-12, atol=1e-12)):
        raise ValueError("benchmark timings are missing, nonfinite or inconsistent")
    baseline, extra = float(np.median(values[0])), float(np.median(values[2]))
    expected = {"median_baseline_us": baseline, "median_extra_us": extra, "relative_overhead": extra / baseline}
    if (timing.get("passed") is not True or timing.get("finite_outputs") is not True
            or extra > 2 or extra / baseline > .10
            or any(type(timing.get(key)) not in (int, float)
                   or not np.isclose(timing[key], value, rtol=1e-12, atol=1e-12) for key, value in expected.items())):
        raise ValueError("benchmark misses its fixed latency limits")


def ordinary_config(value):
    config = ModelConfig.from_json(value)
    actual, expected = json.loads(config.to_json()), json.loads(ModelConfig().to_json())
    for item in (actual, expected):
        item.pop("head_act")
        item["extra"] = {key: v for key, v in item["extra"].items() if v}
    if actual != expected:
        raise ValueError("cache baseline must be the ordinary two-layer GRU128")
    return config


def load_base(device):
    checkpoint = torch.load(BASE, map_location="cpu", weights_only=True)
    model = SeqModel(ordinary_config(checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if (any(not torch.isfinite(value).all() for value in model.state_dict().values())
            or (model.feat_std <= 0).any()):
        raise ValueError("base checkpoint contains invalid weights or feature scales")
    return model.to(device=device, dtype=torch.float32).eval()


@torch.no_grad()
def full_prefix_arrays(model, x, chunk=1000):
    """Retain the base model's complete recurrent prefix across sampled windows."""
    features = np.empty((*x.shape[:2], 224), np.float32)
    predictions = np.empty((*x.shape[:2], 2), np.float32)
    state = None
    for start in range(0, x.shape[1], chunk):
        current = x[:, start:start + chunk]
        feature_state = model.init_feat_state(current[:, 0]) if state is None else state[0]
        raw, _ = model.features(current, feature_state)
        normalized = (raw - model.feat_mean) / model.feat_std
        prediction, state = model(current, state)
        if not torch.isfinite(normalized).all() or not torch.isfinite(prediction).all():
            raise ValueError("cache features and predictions must be finite")
        features[:, start:start + len(current[0])] = normalized.cpu().numpy()
        predictions[:, start:start + len(current[0])] = prediction.cpu().numpy()
    return features, predictions


def allocate_arrays(directory, role):
    directory.mkdir(exist_ok=False)
    count = sum(map(len, role["starts"]))
    return {name: np.lib.format.open_memmap(directory / f"{name}.npy", mode="w+", dtype=dtype,
                                           shape=(count, *shape)) for name, (dtype, shape) in ARRAYS.items()}


def write_windows(arrays, offset, ids, starts, features, base, y, p3):
    """Copy selected windows before reusable source buffers are released."""
    length = features.shape[1]
    if (features.shape != (len(ids), length, 224) or base.shape != (len(ids), length, 2)
            or y.shape != base.shape or p3.shape != (len(ids), length) or len(starts) != len(ids)
            or not np.isfinite(y).all() or not np.isfinite(p3).all() or (p3 < 0).any()):
        raise ValueError("invalid aligned cache batch")
    for row, (row_id, selected) in enumerate(zip(ids, starts, strict=True)):
        for start in selected:
            if start < 0 or start >= length or start % WINDOW:
                raise ValueError("cache windows must begin at valid aligned rows")
            size = min(WINDOW, length - start)
            for name, source in (("features", features), ("base", base), ("y", y), ("p3", p3)):
                arrays[name][offset].fill(0)
                arrays[name][offset, :size] = source[row, start:start + size]
            arrays["mask"][offset] = (np.arange(start, start + WINDOW) >= WARMUP) & (np.arange(WINDOW) < size)
            arrays["ids"][offset], arrays["starts"][offset] = row_id, start
            offset += 1
    return offset


def finish_arrays(directory, arrays):
    receipt = {}
    for name, array in arrays.items():
        array.flush()
        path = directory / f"{name}.npy"
        receipt[name] = {"file": path.name, "sha256": digest(path),
                         "shape": list(array.shape), "dtype": array.dtype.str}
    return receipt


def cache_role(directory, role, split, model, device, provenance, batch):
    arrays = allocate_arrays(directory, role)
    ids = np.asarray(role["ids"], np.int64)
    batches = [ids[start:start + batch] for start in range(0, len(ids), batch)]
    cursor, offset = 0, 0
    for x, y, _mask, p3 in Prefetcher(split, batches, depth=1, with_p=True, reuse=True):
        selected = ids[cursor:cursor + len(x)]
        starts = role["starts"][cursor:cursor + len(x)]
        features, base = full_prefix_arrays(model, x.to(device, non_blocking=True))
        offset = write_windows(arrays, offset, selected, starts, features, base, y.numpy(), p3.numpy())
        cursor += len(x)
    if cursor != len(ids) or offset != len(arrays["ids"]):
        raise ValueError("cache did not cover the exact frozen windows")
    receipt = finish_arrays(directory, arrays)
    metadata = {**provenance, "complete": True, "role": directory.name,
                "sequence_ids": role["ids"], "sequence_chains": role["chains"],
                "windows": offset, "scored_rows": int(arrays["mask"].sum()),
                "inclusion_weight": role["inclusion_weight"], "arrays": receipt}
    with (directory / "meta.json").open("x") as output:
        json.dump(metadata, output, indent=2, allow_nan=False)
        output.write("\n")
    return metadata


def cache(plan_path, benchmark_path, out, batch=8):
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"refuse existing cache directory: {out}")
    if batch not in (8, 16):
        raise ValueError("cache batch must be 8 or 16 sequences")
    plan = load_plan(plan_path)
    benchmark = require_benchmark(benchmark_path)
    provenance = {"schema_version": 1, "experiment": "r13_fast_memory",
                  "plan": {"path": str(Path(plan_path).resolve()), "sha256": digest(plan_path)},
                  "benchmark": benchmark, "protocol_sha256": digest(PROTOCOL),
                  "source_sha256": source_hashes(), "checkpoint": {"path": str(BASE), "sha256": digest(BASE)}}
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.30)
    device = torch.device("cuda")
    model, split = load_base(device), Split("train", "P3")
    if split.Pa is None or split.X.shape != (plan["parent_cohort"]["receipt"]["n_train"], T, 112):
        raise ValueError("training data shape or mandatory P3 weights differ")
    roles = {role: cache_role(out / role, plan["roles"][role], split, model, device, provenance, batch)
             for role in ROLES}
    if source_hashes() != provenance["source_sha256"] or digest(BASE) != provenance["checkpoint"]["sha256"]:
        raise ValueError("cache source or checkpoint changed during extraction")
    metadata = {**provenance, "complete": True, "roles": {role: digest(out / role / "meta.json") for role in roles}}
    with (out / "meta.json").open("x") as output:
        json.dump(metadata, output, indent=2, allow_nan=False)
        output.write("\n")
    return metadata


def load_cache(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "meta.json").read_text())
    if (metadata.get("schema_version") != 1 or metadata.get("experiment") != "r13_fast_memory"
            or metadata.get("complete") is not True or set(metadata.get("arrays", {})) != set(ARRAYS)):
        raise ValueError("cache is incomplete or has an unknown schema")
    arrays = {}
    for name, (dtype, shape) in ARRAYS.items():
        receipt, path = metadata["arrays"][name], directory / f"{name}.npy"
        if receipt.get("file") != path.name or digest(path) != receipt.get("sha256"):
            raise ValueError(f"cached {name} hash differs")
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        if (value.shape != (metadata["windows"], *shape) or value.dtype != np.dtype(dtype)
                or list(value.shape) != receipt.get("shape") or value.dtype.str != receipt.get("dtype")):
            raise ValueError(f"cached {name} shape or dtype differs")
        arrays[name] = value
    return arrays, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan-only", action="store_true")
    modes.add_argument("--cache", action="store_true")
    parser.add_argument("--plan", default=str(RUNS / "r13_fast_memory/plan.json"))
    parser.add_argument("--parent-cohort", default=str(RUNS / "r12_input_pretraining/cohort.json"))
    parser.add_argument("--benchmark", default=str(RUNS / "r13_fast_memory/bench.json"))
    parser.add_argument("--out", default=str(RUNS / "r13_fast_memory/cache"))
    parser.add_argument("--batch", type=int, choices=(8, 16), default=8)
    args = parser.parse_args()
    if args.plan_only:
        plan = write_plan(args.plan, args.parent_cohort)
        print(json.dumps({"plan": args.plan, "sha256": digest(args.plan),
                          "cohorts": {role: len(value["ids"]) for role, value in plan["roles"].items()}}))
    else:
        result = cache(args.plan, args.benchmark, args.out, args.batch)
        print(json.dumps({"cache": args.out, "complete": result["complete"]}))


if __name__ == "__main__":
    main()
