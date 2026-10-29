"""One preregistered frozen prefix-context screen on fitting-train sequences only.

python -m scripts.prefix_context_probe --out runs/r9_public_followup/prefix_context_screen.json \
    --device cuda --batch 32
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from connectome.data import ROOT
from connectome.metric import _wp_from_moments
from connectome.model import ModelConfig, SeqModel
from connectome.train import RUNS, detach, git_sha
from scripts.layer_probe import Capture, bootstrap
from scripts.prefix_context_core import (
    CONTEXT_DIM,
    HIDDEN_DIM,
    KINDS,
    LAMBDAS,
    PAIR_INDICES,
    PREFIX,
    PRODUCT_PAIRS,
    ROWS,
    SEED,
    SHRINK,
    fit_pair,
    prefix_features,
    sampled_rows,
    select_cohorts,
    validate_samples,
)

PLAN_SHA256 = "84b54af8a0eb928ba2abfe80e87b2e2aea73e997e3316cf58c8a6a5b6b9ae23a"
PLAN_PATH = "r9_public_followup/prefix_context_plan_v2.json"
BASE_RUN = "gru128_ens6_e6"
COHORT_NAMES = ("fit0", "eval0", "fit1", "eval1")
CONTROLS = ("additive", "shuffled_interaction_only", "hidden_products")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_output(path):
    path = Path(path)
    if path.suffix != ".json":
        raise ValueError("--out must be a new .json report path")
    for target in (path, path.with_suffix(".npz")):
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"refusing to overwrite {target}")


def checked_metadata(meta):
    args = meta.get("args", {})
    if args.get("train_on_valid") != "" or args.get("init") != "" or args.get("holdout") != 400:
        raise ValueError("base must explicitly declare train-only, init='', and holdout=400")
    if any(args.get(k, 0) for k in ("no_train_data", "max_train", "bag_frac", "folds")):
        raise ValueError("base metadata must use the complete fixed fitting pool")


def load_base(device):
    plan_path = RUNS / PLAN_PATH
    if sha256(plan_path) != PLAN_SHA256:
        raise ValueError("preregistered V2 plan hash differs")
    plan = json.loads(plan_path.read_text())
    checkpoint = RUNS / BASE_RUN / "last.pt"
    metadata_path = checkpoint.with_name("meta.json")
    metadata = json.loads(metadata_path.read_text())
    checked_metadata(metadata)
    if sha256(checkpoint) != plan["checkpoint_sha256"]:
        raise ValueError("frozen base differs from the preregistered checkpoint")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = ModelConfig.from_json(saved["config"])
    if (cfg.rnn != "gru" or cfg.layers != 2 or cfg.hidden != 128 or cfg.d_in != 128
            or cfg.extra or cfg.head_hidden or cfg.residual):
        raise ValueError("fixed probe requires the plain two-layer GRU128 linear-head base")
    model = SeqModel(cfg).float()
    model.load_state_dict(saved["state_dict"], strict=True)
    model.requires_grad_(False)
    return model.to(device).eval(), {"plan_path": str(plan_path), "plan_sha256": PLAN_SHA256,
                                    "plan": plan, "checkpoint": str(checkpoint),
                                    "checkpoint_sha256": sha256(checkpoint),
                                    "metadata_sha256": sha256(metadata_path), "metadata": metadata}


def open_inputs():
    arrays = {name: np.load(ROOT / "train" / f"{name}.npy", mmap_mode="r", allow_pickle=False)
              for name in ("X", "Y", "P3")}
    x, y, p3 = (arrays[k] for k in ("X", "Y", "P3"))
    if (x.ndim != 3 or x.shape[1:] != (20_000, 112) or x.dtype != np.float32
            or y.shape != (*x.shape[:2], 2) or y.dtype != np.float32 or p3.shape != x.shape[:2]
            or p3.dtype not in (np.float16, np.float32)):
        raise ValueError("unexpected train array shape or dtype")
    # Only the valid-X header/shape is consulted to validate the concatenated chain map.
    valid_header = np.load(ROOT / "valid/X.npy", mmap_mode="r", allow_pickle=False)
    if valid_header.ndim != 3 or valid_header.shape[1:] != (20_000, 112):
        raise ValueError("unexpected valid-X shape metadata")
    n_valid = len(valid_header)
    chain_path, tick_path = RUNS / "probes/chain_ids_m2.npy", RUNS / "probes/train_tick.npy"
    chains, ticks = np.load(chain_path, allow_pickle=False), np.load(tick_path, allow_pickle=False)
    if ticks.shape != (len(x),) or not np.isfinite(ticks).all() or (ticks <= 0).any() or len(np.unique(ticks)) != 4:
        raise ValueError("invalid four-class train_tick metadata")
    classes = np.searchsorted(np.unique(ticks), ticks).astype(np.int64)
    cohorts, selection = select_cohorts(chains, len(x), n_valid)
    metadata = {name: {"path": str(ROOT / "train" / f"{name}.npy"),
                       "shape": list(value.shape), "dtype": str(value.dtype)} for name, value in arrays.items()}
    return arrays, cohorts, chains[:len(x)], classes, {
        "selection": selection, "train_arrays": metadata, "valid_shape_only": list(valid_header.shape),
        "chain_sha256": sha256(chain_path), "train_tick_sha256": sha256(tick_path),
        "lattice_values": np.unique(ticks).tolist(),
        "lattice_use": "class_route_eval convention; diagnostic shuffle strata only, never predictor inputs"}


@torch.no_grad()
def extract(model, arrays, ids, chains, classes, batch, device):
    """Forward every prefix in order; retain only the fixed sampled h2/prediction rows."""
    ids = np.asarray(ids, np.int64)
    if batch < 1 or not len(ids) or len(np.unique(ids)) != len(ids) or (ids < 0).any() or (ids >= len(arrays["X"])).any():
        raise ValueError("positive batch and unique in-range sequence IDs required")
    length = arrays["X"].shape[1]
    rows = sampled_rows(ids, length)
    hidden = np.empty((len(ids), ROWS, model.cfg.hidden), np.float32)
    pred, observed = np.empty((len(ids), ROWS, 2), np.float32), np.zeros((len(ids), ROWS), bool)
    context = prefix_features(np.asarray(arrays["X"][ids, :PREFIX]))
    with Capture(model) as capture:
        for start in range(0, len(ids), batch):
            seqs, positions = ids[start:start + batch], rows[start:start + batch]
            state = None
            for offset in range(0, length, 1000):
                x = torch.from_numpy(np.array(arrays["X"][seqs, offset:offset + 1000], dtype=np.float32)).to(device)
                predictions, state = model(x, state)
                state = detach(state, clone=True)
                bi, ri = np.nonzero((positions >= offset) & (positions < offset + x.shape[1]))
                if not len(bi):
                    continue
                ti = positions[bi, ri] - offset
                ib, it = torch.as_tensor(bi, device=device), torch.as_tensor(ti, device=device)
                hidden[start + bi, ri] = capture.values["h2"][ib, it].float().cpu().numpy()
                pred[start + bi, ri] = predictions[ib, it].float().cpu().numpy()
                observed[start + bi, ri] = True
    if not observed.all():
        raise RuntimeError("not every requested frozen row was extracted")
    packet = {"ids": ids, "chains": chains[ids], "classes": classes[ids], "rows": rows,
              "inverse": np.full(rows.shape, (length - PREFIX) / ROWS, np.float64),
              "context": context, "hidden": hidden, "pred": pred,
              "y": np.asarray(arrays["Y"][ids[:, None], rows], np.float32),
              "p3": np.asarray(arrays["P3"][ids[:, None], rows], np.float32)}
    validate_samples(packet)
    return packet


def score_moments(value):
    total = value.sum(0)
    targets = [_wp_from_moments(total[:, k]) for k in range(2)]
    return {"mean": float(np.mean(targets)), "t0": targets[0], "t1": targets[1]}


def summarize(moments, chains, seed):
    scores = {part: {kind: score_moments(value) for kind, value in families.items()}
              for part, families in moments.items()}
    all_rows = moments["all"]
    comparisons = {reference: {"gain": scores["all"]["interaction"]["mean"] - scores["all"][reference]["mean"],
                               "ci95": bootstrap(all_rows[reference], all_rows["interaction"], chains,
                                                 seed=seed, repeats=1000)} for reference in ("base", *CONTROLS)}
    checks = {"gain_base": comparisons["base"]["gain"] >= .002,
              **{f"gain_{key}": comparisons[key]["gain"] >= .001 for key in CONTROLS},
              **{f"ci_lower_{key}": comparisons[key]["ci95"][0] > 0 for key in CONTROLS},
              **{f"target_{target}_no_loss": scores["all"]["interaction"][target] >= scores["all"]["base"][target] - .0005
                 for target in ("t0", "t1")}}
    return {"scores": scores, "interaction_comparisons": comparisons,
            "checks": checks, "passed": bool(all(checks.values())),
            "sequences": len(chains), "known_chains": len(np.unique(chains))}


def screen(packets, device):
    if set(packets) != set(COHORT_NAMES):
        raise ValueError("exactly four named fitting/evaluation cohorts required")
    for i, name in enumerate(COHORT_NAMES):
        for other in COHORT_NAMES[:i]:
            if np.intersect1d(packets[name]["chains"], packets[other]["chains"]).size:
                raise ValueError("screen cohorts share known recording chains")
    report, saved, evaluated = {"pairs": {}, "evaluations": {}}, {}, []
    for pair in range(2):
        fit, evaluation = packets[f"fit{pair}"], packets[f"eval{pair}"]
        fitted, artifacts, moments = fit_pair(fit, evaluation, pair, device)
        report["pairs"][str(pair)] = fitted
        report["evaluations"][f"eval{pair}"] = summarize(moments, evaluation["chains"], SEED + pair)
        saved.update({f"pair{pair}_{key}": value for key, value in artifacts.items()})
        saved.update({f"eval{pair}_{part}_{kind}_moments": value
                      for part, families in moments.items() for kind, value in families.items()})
        evaluated.append(moments)
    pooled = {part: {kind: np.concatenate([value[part][kind] for value in evaluated]) for kind in ("base", *KINDS)}
              for part in ("all", "early_99_500")}
    chains = np.concatenate([packets[f"eval{pair}"]["chains"] for pair in range(2)])
    report["evaluations"]["pooled"] = summarize(pooled, chains, SEED + 2)
    report["passed"] = all(report["evaluations"][f"eval{pair}"]["passed"] for pair in range(2))
    for name, packet in packets.items():
        saved.update({f"{name}_{key}": value for key, value in packet.items()})
    saved.update(hidden_product_pair_indices=PAIR_INDICES, hidden_product_pairs=PRODUCT_PAIRS)
    return report, saved


def write_outputs(path, report, arrays):
    """Reserve both new paths exclusively; remove only our incomplete outputs on failure."""
    path = Path(path)
    validate_output(path)
    json.dumps(report, allow_nan=False)
    if any(np.asarray(value).dtype.hasobject for value in arrays.values()):
        raise ValueError("object arrays are not permitted in the receipt")
    path.parent.mkdir(parents=True, exist_ok=True)
    created, handles = [], []
    archive = path.with_suffix(".npz")
    try:
        text_stream = path.open("x")
        created.append(path)
        handles.append(text_stream)
        binary_stream = archive.open("xb")
        created.append(archive)
        handles.append(binary_stream)
        np.savez(binary_stream, **arrays)
        binary_stream.close()
        report = {**report, "artifact_npz": str(archive), "artifact_sha256": sha256(archive)}
        text_stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda", "cuda:0"))
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    try:
        validate_output(args.out)
        if args.batch < 1:
            raise ValueError("--batch must be positive")
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0" if args.device == "cuda" else args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.3, device)
    started = time.monotonic()
    model, provenance = load_base(device)
    arrays, cohorts, chains, classes, inputs = open_inputs()
    repository = Path(__file__).resolve().parents[1]
    sources = [Path(__file__), repository / "scripts/prefix_context_core.py", repository / "scripts/layer_probe.py",
               *sorted((repository / "connectome").glob("*.py"))]
    source_hashes = {str(path.relative_to(repository)): sha256(path) for path in sources}
    packets = {}
    for name, ids in zip(COHORT_NAMES, cohorts):
        packets[name] = extract(model, arrays, ids, chains, classes, args.batch, device)
        print(json.dumps({"extracted": name, "sequences": len(ids), "sampled_rows": len(ids) * ROWS}), flush=True)
    report, saved = screen(packets, device)
    report.update(provenance=provenance, inputs=inputs, source_version=git_sha(), source_sha256=source_hashes,
                  precision="FP32 frozen forward, TF32 disabled; FP64 PCA/ridge/moments; FP32 clipped predictions",
                  versions={"numpy": np.__version__, "torch": torch.__version__},
                  constants={"seed": SEED, "rows": ROWS, "prefix": PREFIX, "context_pca": CONTEXT_DIM,
                             "hidden_pca": HIDDEN_DIM, "lambdas": LAMBDAS, "shrink": SHRINK,
                             "holdout": 400, "holdout_seed": 0, "sequences_per_cohort": 256,
                             "forward_chunk": 1000, "P3_floor": 0,
                             "row_seed_entropy": "[20261029,1,sequence_id]", "bootstrap_repeats": 1000,
                             "hidden_product_pair_indices": PAIR_INDICES.tolist(), "hidden_product_pairs": PRODUCT_PAIRS.tolist()},
                  cohorts={name: {"ids": packet["ids"].tolist(), "chains": packet["chains"].tolist(),
                                  "early_sampled_rows": int(np.count_nonzero(packet["rows"] < 500))}
                           for name, packet in packets.items()}, elapsed_seconds=time.monotonic() - started,
                  limitations=["The frozen base was trained on these evaluation sequences; this is a fitting-data screen.",
                               "A pass supports this explicit basis against the fixed controls, not new information absent from h2.",
                               "This does not establish recurrent-transition improvement or permit training, export or submission.",
                               "Known recording-chain links are incomplete; P3 is a proxy for the official mask and has no floor.",
                               "Intervals condition on the fixed row sample and omit sampling and research-selection uncertainty.",
                               "No validation labels or train-holdout scores were read; valid-X shape metadata only.",
                               "Full raw data files and historical teacher lineage were not hashed or independently verified."])
    if device.type == "cuda":
        report["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(device)
    write_outputs(args.out, report, saved)
    print(json.dumps({"saved": str(args.out), "passed": report["passed"],
                      "evaluations": report["evaluations"]}), flush=True)


if __name__ == "__main__":
    main()
