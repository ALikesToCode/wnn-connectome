"""Run the single fixed fitting-data signed-area screen; no backbone fitting.

python -m scripts.path_area_probe --out runs/r10_path_area/screen.json --device cuda --batch 32
"""
import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from connectome.data import ROOT
from connectome.model import ModelConfig, SeqModel
from connectome.train import RUNS, detach, git_sha
from scripts.layer_probe import LAMBDAS, SHRINK, Capture
from scripts.path_area_features import (
    COHORT_NAMES,
    HIDDEN_DIM,
    PAIR_INDICES,
    PREFIX,
    PRODUCT_PAIRS,
    ROWS,
    SEED,
    WINDOW,
    path_features,
    project_raw,
    sampled_rows,
    select_cohorts,
    source_projection,
    validate_samples,
)
from scripts.path_area_readout import screen
from scripts.prefix_context_probe import (
    checked_metadata,
    sha256,
    validate_output,
    write_outputs,
)

PLAN_PATH = "r10_path_area/plan.json"
PLAN_SHA256 = "a4d126525caa719405679428a2337e86d07ab3f6bab12a27a8b8bdf53a97d241"
BASE_RUN = "gru128_ens6_e6"
FORWARD_CHUNK = 1000


def load_base(device):
    repository, plan_path = RUNS.parent, RUNS / PLAN_PATH
    if sha256(plan_path) != PLAN_SHA256:
        raise ValueError("preregistered signed-area plan hash differs")
    plan = json.loads(plan_path.read_text())
    protocol_path, prior_path = (repository / plan[key] for key in ("protocol_path", "prior_cohorts"))
    for path, expected in ((protocol_path, plan["protocol_sha256"]), (prior_path, plan["prior_cohorts_sha256"])):
        if sha256(path) != expected:
            raise ValueError("preregistered protocol or prior cohort hash differs")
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
        raise ValueError("fixed screen requires the plain two-layer GRU128 linear-head base")
    model = SeqModel(cfg).float()
    model.load_state_dict(saved["state_dict"], strict=True)
    projection = source_projection(model.inp.weight.detach().numpy(), model.feat_mean.numpy(), model.feat_std.numpy())
    model.requires_grad_(False)
    provenance = {"plan_path": str(plan_path), "plan_sha256": PLAN_SHA256, "plan": plan,
                  "protocol_path": str(protocol_path), "protocol_sha256": plan["protocol_sha256"],
                  "prior_cohorts": str(prior_path), "prior_cohorts_sha256": plan["prior_cohorts_sha256"],
                  "checkpoint": str(checkpoint), "checkpoint_sha256": plan["checkpoint_sha256"],
                  "metadata_sha256": sha256(metadata_path), "metadata": metadata}
    return model.to(device).eval(), projection, json.loads(prior_path.read_text()), provenance


def prior_identifiers(prior, chains, n_train):
    if set(prior.get("cohorts", {})) != set(COHORT_NAMES):
        raise ValueError("exactly four prior cohorts are required")
    result = []
    for name in COHORT_NAMES:
        ids, recorded_chains = (np.asarray(prior["cohorts"][name][key]) for key in ("ids", "chains"))
        if (ids.shape != (256,) or ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= n_train).any()
                or recorded_chains.shape != ids.shape or not np.array_equal(chains[ids], recorded_chains)):
            raise ValueError("invalid prior IDs or changed prior chain assignments")
        result.append(ids)
    ids = np.concatenate(result)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("prior cohorts contain duplicate sequence IDs")
    return ids


def open_inputs(prior):
    arrays = {name: np.load(ROOT / "train" / f"{name}.npy", mmap_mode="r", allow_pickle=False)
              for name in ("X", "Y", "P3")}
    x, y, p3 = (arrays[k] for k in ("X", "Y", "P3"))
    if (x.ndim != 3 or x.shape[1:] != (20_000, 112) or x.dtype != np.float32
            or y.shape != (*x.shape[:2], 2) or y.dtype != np.float32 or p3.shape != x.shape[:2]
            or p3.dtype not in (np.float16, np.float32)):
        raise ValueError("unexpected train array shape or dtype")
    # Opening these memmaps consults headers only; no validation labels or masks are opened.
    valid_header = np.load(ROOT / "valid/X.npy", mmap_mode="r", allow_pickle=False)
    if valid_header.ndim != 3 or valid_header.shape[1:] != (20_000, 112):
        raise ValueError("unexpected valid-X shape metadata")
    chain_path = RUNS / "probes/chain_ids_m2.npy"
    chains = np.load(chain_path, allow_pickle=False)
    if chains.shape != (len(x) + len(valid_header),) or chains.dtype.kind not in "iu" or (chains < 0).any():
        raise ValueError("invalid complete nonnegative integer chain metadata")
    prior_ids = prior_identifiers(prior, chains, len(x))
    cohorts, selection = select_cohorts(chains, len(x), len(valid_header), prior_ids)
    metadata = {name: {"path": str(ROOT / "train" / f"{name}.npy"),
                       "shape": list(value.shape), "dtype": str(value.dtype)} for name, value in arrays.items()}
    return arrays, cohorts, chains[:len(x)], {"selection": selection, "train_arrays": metadata,
                                             "valid_shape_only": list(valid_header.shape),
                                             "chain_sha256": sha256(chain_path)}


def array_hasher(shape, dtype):
    header = json.dumps([list(shape), np.dtype(dtype).str], separators=(",", ":")).encode() + b"\n"
    return hashlib.sha256(header)


def array_hash(value):
    value = np.ascontiguousarray(value)
    digest = array_hasher(value.shape, value.dtype)
    digest.update(value.tobytes())
    return digest.hexdigest()


@torch.no_grad()
def extract(model, arrays, ids, chains, projection, batch, device):
    """Carry recurrent state across chunks and reset it for every sequence batch."""
    ids = np.asarray(ids, np.int64)
    if batch < 1 or not len(ids) or len(np.unique(ids)) != len(ids) or (ids < 0).any() or (ids >= len(arrays["X"])).any():
        raise ValueError("positive batch and unique in-range sequence IDs required")
    length, rows = arrays["X"].shape[1], sampled_rows(ids, arrays["X"].shape[1])
    hidden = np.empty((len(ids), ROWS, model.cfg.hidden), np.float32)
    pred, observed = np.empty((len(ids), ROWS, 2), np.float32), np.zeros((len(ids), ROWS), bool)
    hashes = [array_hasher((length, 112), np.float32) for _ in ids]
    features = []
    with Capture(model) as capture:
        for start in range(0, len(ids), batch):
            seqs, positions = ids[start:start + batch], rows[start:start + batch]
            state, q = None, np.empty((len(seqs), length, 8), np.float64)
            for offset in range(0, length, FORWARD_CHUNK):
                raw = np.array(arrays["X"][seqs, offset:offset + FORWARD_CHUNK], dtype=np.float32)
                if not np.isfinite(raw).all():
                    raise ValueError("nonfinite frozen-forward inputs")
                for i, value in enumerate(raw):
                    hashes[start + i].update(value.tobytes())
                q[:, offset:offset + raw.shape[1]] = project_raw(raw, projection)
                predictions, state = model(torch.from_numpy(raw).to(device), state)
                state = detach(state, clone=True)
                bi, ri = np.nonzero((positions >= offset) & (positions < offset + raw.shape[1]))
                if len(bi):
                    ib, it = torch.as_tensor(bi, device=device), torch.as_tensor(positions[bi, ri] - offset, device=device)
                    hidden[start + bi, ri] = capture.values["h2"][ib, it].float().cpu().numpy()
                    pred[start + bi, ri] = predictions[ib, it].float().cpu().numpy()
                    observed[start + bi, ri] = True
            features.append(path_features(q, seqs, positions))
    if not observed.all():
        raise RuntimeError("not every requested frozen row was extracted")
    packet = {"ids": ids, "chains": chains[ids], "rows": rows,
              "inverse": np.full(rows.shape, (length - PREFIX) / ROWS, np.float64),
              "hidden": hidden, "pred": pred,
              "y": np.asarray(arrays["Y"][ids[:, None], rows], np.float32),
              "p3": np.asarray(arrays["P3"][ids[:, None], rows], np.float32),
              **{key: np.concatenate([value[key] for value in features]) for key in features[0]}}
    validate_samples(packet)
    return packet, {"raw_X_per_sequence_sha256": {str(sid): digest.hexdigest() for sid, digest in zip(ids, hashes)},
                    "sample_packet_sha256": {key: array_hash(value) for key, value in packet.items()},
                    "hash_encoding": "SHA256(JSON([shape,dtype.str],compact)+newline+C-order bytes); X in sequence row order"}


def validate_paths(path):
    validate_output(path)
    preflight = Path(path).with_suffix(".preflight.json")
    if preflight.exists() or preflight.is_symlink():
        raise FileExistsError(f"refusing to overwrite {preflight}")
    return preflight


def persist_preflight(path, cohorts, chains, length, provenance, inputs, source_hashes, projection):
    target = validate_paths(path)
    receipt = {"recorded_at_utc": datetime.now(UTC).isoformat(),
               "inference_or_label_selection": False, "provenance": provenance, "inputs": inputs,
               "source_version": git_sha(), "source_sha256": source_hashes,
               "projection_sha256": {key: array_hash(value) for key, value in projection.items()},
               "cohorts": {name: {"ids": ids.tolist(), "chains": chains[ids].tolist(),
                                   "rows": sampled_rows(ids, length).tolist()}
                           for name, ids in zip(COHORT_NAMES, cohorts)}}
    text = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as stream:
        stream.write(text)
    return {"path": str(target), "sha256": sha256(target)}


def constants():
    return {"seed": SEED, "rows": ROWS, "prefix": PREFIX, "window_transitions": WINDOW,
            "instrument_dimensions": 4, "hidden_pca": HIDDEN_DIM, "lambdas": LAMBDAS, "shrink": SHRINK,
            "holdout": 400, "holdout_seed": 0, "sequences_per_cohort": 256, "forward_chunk": FORWARD_CHUNK,
            "P3_floor": 0, "row_seed_entropy": "[2026102902,1,sequence_id]",
            "shuffle_seed_entropy": "[2026102902,3,sequence_id,row]", "bootstrap_repeats": 1000,
            "hidden_product_pair_indices": PAIR_INDICES.tolist(), "hidden_product_pairs": PRODUCT_PAIRS.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda", "cuda:0"))
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    try:
        validate_paths(args.out)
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
    started_at_utc = datetime.now(UTC).isoformat()
    model, projection, prior, provenance = load_base(device)
    arrays, cohorts, chains, inputs = open_inputs(prior)
    repository = Path(__file__).resolve().parents[1]
    sources = [Path(__file__), *[repository / "scripts" / name for name in
               ("path_area_features.py", "path_area_readout.py", "prefix_context_core.py", "prefix_context_probe.py", "layer_probe.py")],
               *sorted((repository / "connectome").glob("*.py"))]
    source_hashes = {str(path.relative_to(repository)): sha256(path) for path in sources}
    preflight = persist_preflight(args.out, cohorts, chains, arrays["X"].shape[1],
                                  provenance, inputs, source_hashes, projection)
    packets, content_hashes = {}, {}
    for name, ids in zip(COHORT_NAMES, cohorts):
        packets[name], content_hashes[name] = extract(model, arrays, ids, chains, projection, args.batch, device)
        print(json.dumps({"extracted": name, "sequences": len(ids), "sampled_rows": len(ids) * ROWS}), flush=True)
    report, saved = screen(packets, device)
    saved.update({f"projection_{key}": value for key, value in projection.items()})
    report.update(provenance=provenance, preflight=preflight, inputs=inputs, input_content_sha256=content_hashes,
                  source_version=git_sha(), source_sha256=source_hashes, constants=constants(),
                  versions={"numpy": np.__version__, "torch": torch.__version__, "cuda": torch.version.cuda},
                  runtime={"device": str(device), "batch": args.batch, "cpu_threads": 2,
                           "started_at_utc": started_at_utc, "finished_at_utc": datetime.now(UTC).isoformat(),
                           "elapsed_seconds": time.monotonic() - started},
                  precision="FP32 frozen forward; TF32 disabled; FP64 projection, areas, PCA and ridge; FP32 clipped predictions",
                  limitations=["The frozen backbone trained on these evaluation sequences; this is a fitting-data screen.",
                               "A pass supports this fixed basis against the controls, not new observations or recurrent improvement.",
                               "A pass only permits a separately specified training experiment, never export or submission.",
                               "Known chain links are incomplete; P3 is a mask proxy; intervals condition on the sampled rows.",
                               "Research-selection uncertainty is omitted; pooled results cannot rescue either failed cohort.",
                               "Projection is a learned basis with no assumed physical semantics; actual tied SVD bases are saved.",
                               "Input hashes cover all selected raw X and sampled Y/P3, not unrelated full dataset files.",
                               "Only valid-X shape metadata was read; no valid labels or training-holdout scores."])
    if device.type == "cuda":
        report["runtime"]["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(device)
    write_outputs(args.out, report, saved)
    print(json.dumps({"saved": str(args.out), "passed": report["passed"], "evaluations": report["evaluations"]}), flush=True)


if __name__ == "__main__":
    main()
