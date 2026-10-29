"""Apply the frozen next-event diagnostic to two existing causal students.

Only --plan and --out are operational options. The sibling NPZ keeps sequence
moments in (holdout, bucket, moment, target) order, including zero-masked class
strata. Future X defines retrospective strata, never an input to either model.
"""
import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from connectome.data import WARMUP, Split, T, holdout_split
from connectome.metric import predict_split
from connectome.train import git_sha
from scripts.followup_eval import (
    load_run,
    moments,
    sha256,
    validate_outputs,
    write_report,
)

REPOSITORY = Path(__file__).resolve().parents[1]
RUN_NAMES = ("gru128_la32a1", "gru128_la64a1")
N_TRAIN, N_VALID, BATCH, TAIL = 10607, 1873, 64, 64
SEED, REPEATS = 2026102904, 10000
BUCKETS = ("dense_1_16", "middle_17_64", "observed_over_64", "no_observed_next")
GROUPS = ("all", "class0", "class1", "class2", "class3")
WEIGHTS, SCORES = ("p3", "all_rows"), ("wp", "t0", "t1")
CONSTANTS = {"holdout": 400, "holdout_seed": 0, "batch": 64, "warmup": 99,
             "right_censor": 64, "event_columns": [0, 22], "buckets": [16, 64],
             "bootstrap_repeats": REPEATS, "bootstrap_seed": SEED,
             "contrast_min": .002, "primary_class": 3}
INPUT_PATHS = {**{key: f"data/train/{key}.npy" for key in ("X", "Y", "P3")},
               "tick": "runs/probes/train_tick.npy", "chain": "runs/probes/chain_ids_m2.npy"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_paths():
    return {str(path.relative_to(REPOSITORY)) for path in (REPOSITORY / "connectome").glob("*.py")} | {
        "scripts/followup_eval.py", "scripts/layer_probe.py", "scripts/event_student_diagnostic.py"}


def file_signature(path):
    value = np.load(path, mmap_mode="r", allow_pickle=False)
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "shape": list(value.shape), "dtype": str(value.dtype)}


def validate_plan(path):
    """Check frozen bytes and array headers before constructing a CUDA model."""
    plan = json.loads(Path(path).read_text())
    require(plan["schema_version"] == 1 and plan["constants"] == CONSTANTS, "fixed diagnostic constants differ")
    protocol = plan["protocol"]
    require(protocol["path"] == "RESEARCH_20261029_EVENT_DIAGNOSTIC.md"
            and sha256(REPOSITORY / protocol["path"]) == protocol["sha256"], "protocol hash differs")
    sources = plan["source_signatures"]
    require(set(sources) == source_paths(), "complete source signature set required")
    for relative, digest in sources.items():
        require(sha256(REPOSITORY / relative) == digest, f"source hash differs: {relative}")
    require([run["name"] for run in plan["runs"]] == list(RUN_NAMES), "fixed run order differs")
    recipes = []
    expected = {"holdout": 400, "init": "", "train_on_valid": "", "epochs": 4, "seed": 0,
                "batch": 128, "chunk": 1000, "lr": .002, "wd": .0001, "warmup_frac": .03,
                "rnn": "gru", "hidden": 128, "layers": 2, "d_in": 128, "distill_alpha": 1.}
    for run, teacher in zip(plan["runs"], ("LA32", "LA64")):
        for kind, filename in (("checkpoint", "last.pt"), ("meta", "meta.json")):
            require(run[kind] == f"runs/{run['name']}/{filename}"
                    and sha256(REPOSITORY / run[kind]) == run[f"{kind}_sha256"], f"{kind} hash/path differs")
        args = json.loads((REPOSITORY / run["meta"]).read_text())["args"]
        require(all(args.get(key) == value for key, value in expected.items())
                and args.get("name") == run["name"] and args.get("distill") == teacher, "fixed training provenance differs")
        recipes.append({key: value for key, value in args.items() if key not in ("name", "distill")})
    require(recipes[0] == recipes[1], "student recipes differ beyond their declared teacher")
    require(set(plan["inputs"]) == set(INPUT_PATHS), "fixed input set differs")
    for key, relative in INPUT_PATHS.items():
        entry, source = plan["inputs"][key], REPOSITORY / relative
        require(entry["path"] == relative, f"input path differs: {key}")
        if key in ("X", "Y", "P3"):
            require(file_signature(source) == entry["signature"], f"input metadata fingerprint differs: {key}")
        else:
            require(sha256(source) == entry["sha256"], f"input content hash differs: {key}")
    return plan


def cohort_metadata(plan):
    signatures = {key: plan["inputs"][key]["signature"] for key in ("X", "Y", "P3")}
    for key, shape in (("X", [N_TRAIN, T, 112]), ("Y", [N_TRAIN, T, 2]), ("P3", [N_TRAIN, T])):
        valid_dtypes = ("float16", "float32") if key == "P3" else ("float32",)
        require(signatures[key]["shape"] == shape and signatures[key]["dtype"] in valid_dtypes, "fixed input shape/dtype differs")
    ticks, chains = (np.load(REPOSITORY / INPUT_PATHS[key], allow_pickle=False) for key in ("tick", "chain"))
    require(ticks.shape == (N_TRAIN,) and np.isfinite(ticks).all(), "invalid tick metadata")
    rounded = np.round(ticks, 6)
    values = np.unique(rounded)
    require(len(values) == 4, "exactly four sorted rounded tick classes required")
    require(chains.shape == (N_TRAIN + N_VALID,) and chains.dtype.kind in "iu" and (chains >= 0).all(), "invalid complete chain metadata")
    _, ids = holdout_split(N_TRAIN, 400, seed=0)
    return {"holdout_ids": ids, "holdout_chain_ids": chains[ids],
            "class_ids": np.searchsorted(values, rounded[ids]), "class_values": values}


def event_buckets(x):
    """-1 excludes warmup/tail; 0..3 are strictly-next-event distance buckets."""
    x = np.asarray(x)
    require(x.ndim == 3 and x.shape[-1] >= 22 and x.shape[1] > WARMUP + TAIL
            and np.isfinite(x).all(), "finite raw sequences with complete follow-up required")
    length = x.shape[1]
    events = np.zeros(x.shape[:2], bool)
    events[:, 1:] = np.any(x[:, 1:, :22] != x[:, :-1, :22], axis=-1)
    positions = np.arange(length)
    inclusive = np.minimum.accumulate(np.where(events, positions, length)[:, ::-1], axis=1)[:, ::-1]
    following = np.concatenate([inclusive[:, 1:], np.full((len(x), 1), length)], axis=1)
    distance = following - positions
    bucket = np.where(following == length, 3, np.where(distance <= 16, 0, np.where(distance <= 64, 1, 2))).astype(np.int8)
    bucket[:, :WARMUP], bucket[:, length - TAIL:] = -1, -1
    return bucket


def content_hasher(shape, dtype):
    header = json.dumps([list(shape), np.dtype(dtype).str], separators=(",", ":")).encode() + b"\n"
    return hashlib.sha256(header)


def prepare_rows(train, ids):
    require(ids.ndim == 1 and ids.dtype.kind in "iu" and len(ids) > 0 and (ids >= 0).all()
            and (np.diff(ids) > 0).all(), "sorted unique sequence IDs required")
    buckets = np.empty((len(ids), T), np.int8)
    p3 = np.empty((len(ids), T), np.float32)
    hashes = {"X": content_hasher((len(ids), T, 112), np.float32),
              "P3": content_hasher((len(ids), T), train.Pa.dtype)}
    for start in range(0, len(ids), BATCH):
        selected = ids[start:start + BATCH]
        x = np.empty((len(selected), T, 112), np.float32)
        train.Xa.read_into(x, selected)
        raw_p3 = np.asarray(train.Pa.mm[selected])
        require(np.isfinite(raw_p3).all() and (raw_p3 >= 0).all() and (raw_p3 <= 1).all(), "invalid P3 probability")
        for key, value in (("X", x), ("P3", raw_p3)):
            hashes[key].update(memoryview(np.ascontiguousarray(value)).cast("B"))
        buckets[start:start + len(selected)] = event_buckets(x)
        p3[start:start + len(selected)] = raw_p3.astype(np.float32)
    return buckets, p3, {key: digest.hexdigest() for key, digest in hashes.items()}


def bucket_moments(pred, labels, p3, buckets):
    require(pred.shape == labels.shape == (*buckets.shape, 2) and p3.shape == buckets.shape
            and np.isin(buckets, [-1, 0, 1, 2, 3]).all(), "incompatible moment inputs")
    return {weight: np.stack([moments(pred, labels, (buckets == bucket) * (p3 if weight == "p3" else 1))
                              for bucket in range(4)], axis=1) for weight in WEIGHTS}


def excluded_masses(labels, p3):
    result = {}
    for weight in WEIGHTS:
        masses = []
        for region in (slice(0, WARMUP), slice(labels.shape[1] - TAIL, None)):
            mass = np.abs(np.clip(labels[:, region].astype(np.float32), -2, 2)).astype(np.float64)
            if weight == "p3":
                mass *= p3[:, region, None].astype(np.float64)
            masses.append(mass.sum(1))
        result[weight] = np.stack(masses, axis=1)
    return result


def score_totals(total):
    w, wy, wp, wyy, wpp, wyp = np.moveaxis(total, -2, 0)
    valid = w >= 1e-8
    my, mp, yy, pp, yp = [np.divide(v, w, out=np.zeros_like(v), where=valid) for v in (wy, wp, wyy, wpp, wyp)]
    sy, sp = np.sqrt(np.maximum(yy - my * my, 0)), np.sqrt(np.maximum(pp - mp * mp, 0))
    defined = valid & (sy > 1e-8) & (sp > 1e-8)
    corr = np.clip(np.divide(yp - my * mp, sy * sp, out=np.zeros_like(w), where=defined), -1, 1)
    return np.concatenate([corr.mean(-1, keepdims=True), corr], axis=-1), ~defined


def required_degenerate(flags):
    # Axes end in (model, weight, stratum, bucket, target), optionally after draws.
    required = np.take(flags[..., :, 0, :, :2, :], [0, 4], axis=-3)
    return required.any(axis=(-4, -3, -2, -1))


def paired_statistics(values, chains, classes, repeats=REPEATS):
    """One chain draw for both models, weights, targets, buckets and class tables."""
    require(values.shape == (2, 2, len(chains), 4, 6, 2) and classes.shape == chains.shape
            and np.isfinite(values).all() and np.isin(classes, np.arange(4)).all(), "invalid paired moments")
    masks = np.stack([np.ones(len(classes), bool), *(classes == c for c in range(4))])
    expanded = values[:, :, None] * masks[None, None, :, :, None, None, None]
    unique, inverse = np.unique(chains, return_inverse=True)
    require(len(unique) > 0, "at least one evaluation chain required")
    grouped = np.zeros((len(unique), 2, 2, 5, 4, 6, 2), np.float64)
    np.add.at(grouped, inverse, np.moveaxis(expanded, 3, 0))
    points, point_bad = score_totals(grouped.sum(0))
    rng, blocks, required_bad = np.random.default_rng(SEED), [], []
    bad_counts = np.zeros(point_bad.shape, np.int64)
    matrix = torch.from_numpy(grouped.reshape(len(unique), -1))
    for start in range(0, repeats, 128):
        counts = np.stack([np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
                           for _ in range(min(128, repeats - start))])
        total = (torch.from_numpy(counts).double() @ matrix).numpy().reshape(-1, 2, 2, 5, 4, 6, 2)
        scores, bad = score_totals(total)
        blocks.append(scores[:, 1] - scores[:, 0])
        bad_counts += bad.sum(0)
        required_bad.append(required_degenerate(bad))
    draws = np.concatenate(blocks)
    return points, point_bad, draws, bad_counts, np.concatenate(required_bad)


def score_dict(value):
    return dict(zip(SCORES, value.tolist()))


def statistic(value, draws):
    return {"difference": score_dict(value), "ci95": dict(zip(SCORES, np.quantile(draws, [.025, .975], axis=0).T.tolist()))}


def summarize_statistics(points, point_bad, draws, bad_counts, required_bad):
    tables = {}
    delta = points[1] - points[0]
    for wi, weight in enumerate(WEIGHTS):
        tables[weight] = {}
        for gi, group in enumerate(GROUPS):
            table = {name: {**statistic(delta[wi, gi, bi], draws[:, wi, gi, bi]),
                           "models": {run: {"score": score_dict(points[mi, wi, gi, bi]),
                                            "undefined_targets": point_bad[mi, wi, gi, bi].tolist(),
                                            "undefined_bootstrap_counts": bad_counts[mi, wi, gi, bi].tolist()}
                                      for mi, run in enumerate(RUN_NAMES)}} for bi, name in enumerate(BUCKETS)}
            table["middle_minus_dense"] = statistic(delta[wi, gi, 1] - delta[wi, gi, 0], draws[:, wi, gi, 1] - draws[:, wi, gi, 0])
            tables[weight][group] = table
    primary = tables["p3"]["all"]
    dense, middle, contrast = (primary[key] for key in (BUCKETS[0], BUCKETS[1], "middle_minus_dense"))
    checks = {"required_statistics_defined": not bool(required_degenerate(point_bad)) and not required_bad.any(),
              "dense_harm": dense["difference"]["wp"] < 0 and dense["ci95"]["wp"][1] < 0,
              "middle_benefit": middle["difference"]["wp"] > 0 and middle["ci95"]["wp"][0] > 0,
              "contrast": contrast["difference"]["wp"] >= .002 and contrast["ci95"]["wp"][0] > 0,
              "class3_contrast": tables["p3"]["class3"]["middle_minus_dense"]["ci95"]["wp"][0] > 0}
    return tables, {key: bool(value) for key, value in checks.items()}


def weight_accounting(bucket_mass, excluded, classes):
    result = {}
    for group, keep in (("all", np.ones(len(classes), bool)), *((f"class{c}", classes == c) for c in range(4))):
        result[group] = {}
        for weight in WEIGHTS:
            rows = np.concatenate([bucket_mass[weight][keep].sum(0), excluded[weight][keep].sum(0)])
            combined = np.column_stack([rows, rows.sum(1)])
            totals = combined.sum(0)
            shares = np.divide(combined, totals, out=np.zeros_like(combined), where=totals > 0)
            result[group][weight] = {"total_mass": dict(zip(("t0", "t1", "combined"), totals.tolist())),
                "regions": {region: {"mass": dict(zip(("t0", "t1", "combined"), mass.tolist())),
                                     "share_of_all_rows": dict(zip(("t0", "t1", "combined"), share.tolist()))}
                            for region, mass, share in zip((*BUCKETS, "excluded_warmup", "excluded_last64"), combined, shares)}}
    return result


def infer(train, cohort, device):
    ids = cohort["holdout_ids"]
    buckets, p3, content_hashes = prepare_rows(train, ids)
    saved = {**cohort, "bucket_counts": np.stack([(buckets == b).sum(1) for b in range(4)], axis=1),
             "excluded_counts": np.broadcast_to(np.array([WARMUP, TAIL], np.int64), (len(ids), 2)).copy()}
    models, all_values, mapping, excluded = {}, [], {}, None
    for mi, name in enumerate(RUN_NAMES):
        model, models[name] = load_run(name, device)
        pred, labels, _ = predict_split(model.float(), train, ids, device, batch=BATCH, chunk=1000)
        digest = content_hasher(labels.shape, labels.dtype)
        digest.update(memoryview(np.ascontiguousarray(labels)).cast("B"))
        require("Y" not in content_hashes or content_hashes["Y"] == digest.hexdigest(), "labels changed between model evaluations")
        content_hashes["Y"] = digest.hexdigest()
        values = bucket_moments(pred, labels, p3, buckets)
        all_values.append(np.stack([values[weight] for weight in WEIGHTS]))
        mapping[name] = {}
        for weight in WEIGHTS:
            mapping[name][weight] = {}
            for group, keep in (("all", np.ones(len(ids), bool)), *((f"class{c}", cohort["class_ids"] == c) for c in range(4))):
                key = f"run{mi:03d}_{weight}_{group}"
                saved[key] = values[weight] * keep[:, None, None, None]
                mapping[name][weight][group] = key
        if excluded is None:
            excluded = excluded_masses(labels, p3)
            for weight in WEIGHTS:
                saved[f"{weight}_bucket_target_mass"] = values[weight][:, :, 0]
                saved[f"{weight}_excluded_target_mass"] = excluded[weight]
        else:
            for weight in WEIGHTS:
                require(np.array_equal(saved[f"{weight}_bucket_target_mass"], values[weight][:, :, 0]), "paired weights changed")
        del model, pred, labels
    return np.stack(all_values), saved, models, mapping, excluded, content_hashes


def configure_cuda():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(.3, device)
    return device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    validate_outputs(args.out, True)
    plan = validate_plan(args.plan)
    plan_hash, cohort = sha256(args.plan), cohort_metadata(plan)
    device = configure_cuda()
    train = Split("train", "P3")
    require(train.Pa is not None, "P3 input is required")
    values, saved, models, mapping, excluded, content_hashes = infer(train, cohort, device)
    points, point_bad, draws, bad_counts, required_bad = paired_statistics(values, cohort["holdout_chain_ids"], cohort["class_ids"])
    tables, checks = summarize_statistics(points, point_bad, draws, bad_counts, required_bad)
    require(sha256(args.plan) == plan_hash, "plan changed during evaluation")
    validate_plan(args.plan)
    saved.update(bootstrap_delta=draws, bootstrap_undefined_target_counts=bad_counts,
                 bootstrap_required_undefined=required_bad)
    bucket_mass = {weight: saved[f"{weight}_bucket_target_mass"] for weight in WEIGHTS}
    report = {"schema_version": 1, "recorded_at_utc": datetime.now(UTC).isoformat(), "git": git_sha(),
              "plan_path": str(args.plan), "plan_sha256": plan_hash, "plan": plan,
              "precision": "FP32, TF32 disabled", "models": models, "tables": tables,
              "checks": checks, "passed": all(checks.values()), "bucket_order": BUCKETS,
              "weight_order": WEIGHTS, "stratum_order": GROUPS, "score_order": SCORES,
              "n_holdout": len(cohort["holdout_ids"]), "known_chains": len(np.unique(cohort["holdout_chain_ids"])),
              "cohort_status": "Research-exposed, training-sequence-excluded reference set; sequence-random, not chain-disjoint from training.",
              "class_status": "Rounded train_tick is label-derived oracle metadata, not a deployable X-only router.",
              "undefined_scores": "Zero placeholders follow organizer arithmetic; flagged values are undefined, not measured correlations.",
              "required_undefined_draws": int(required_bad.sum()), "numpy_version": np.__version__,
              "weight_accounting": weight_accounting(bucket_mass, excluded, cohort["class_ids"]),
              "cohort_content_sha256": content_hashes,
              "content_hash_encoding": "SHA256(JSON([shape,dtype.str],compact)+newline+sorted-sequence C-order bytes); P3 hashes original dtype",
              "input_fingerprint_limit": "X/Y/P3 size, mtime, shape and dtype are metadata fingerprints, not full-file content hashes.",
              "moments_artifact": {"runs": mapping, "sequence_axis": "holdout_ids (train)",
                                   "moment_shape": ["holdout", "bucket", "moment", "target"],
                                   "excluded_order": ["warmup", "last64"],
                                   "bootstrap_delta_shape": ["draw", "weight", "stratum", "bucket", "score"]},
              "limitations": plan["limitations"]}
    write_report(args.out, report, saved)
    print(json.dumps({"out": str(args.out), "passed": report["passed"], "checks": checks}), flush=True)


if __name__ == "__main__":
    main()
