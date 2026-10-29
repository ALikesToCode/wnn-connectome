"""Extract fitting-only frozen teacher/student moments without rebuilding caches."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from connectome.data import ROOT, WARMUP, _Array, holdout_split
from connectome.model import ModelConfig, SeqModel
from connectome.train import git_sha
from scripts.teacher_retention_core import bootstrap, evaluate_gate, summarize

TEACHERS = ("gru256_la16ens_e6", "gru256_la16_e6")
STUDENTS = tuple(f"gru128_{teacher}_e6{suffix}" for suffix in ("", "_s1", "_s2")
                 for teacher in ("ens6", "ens6r"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_cohorts(fitting, chains, size=128):
    groups = np.random.default_rng(20261029).permutation(np.unique(chains[fitting]))
    cohorts = [np.sort(np.random.default_rng(20261030 + i).choice(
        fitting[np.isin(chains[fitting], groups[i::2])], size, replace=False)) for i in range(2)]
    if np.intersect1d(cohorts[0], cohorts[1]).size or np.intersect1d(
            chains[cohorts[0]], chains[cohorts[1]]).size:
        raise ValueError("cohorts must be sequence- and observed-chain-disjoint")
    return cohorts


def teacher_columns(raw, original):
    """Reproduce both fp16 packet writes, preserving raw student predictions."""
    if raw.shape != (*original.shape, 8) or original.ndim != 3 or original.shape[-1] != 2:
        raise ValueError("need eight raw model outputs and two original teacher channels")
    if not np.isfinite(raw).all() or not np.isfinite(original).all():
        raise ValueError("teacher and student predictions must be finite")
    large = (.5 * raw[..., 0] + .5 * raw[..., 1]).astype(np.float16).astype(np.float32)
    old = original.astype(np.float32).clip(-2, 2)
    new = (.5 * old + .5 * large.clip(-2, 2)).astype(np.float16).astype(np.float32).clip(-2, 2)
    return np.concatenate((old[..., None], new[..., None], raw[..., 2:]), axis=-1)


def joint_moments(columns, labels, probability, warmup=WARMUP):
    if (columns.shape != (*labels.shape, 8) or labels.shape != (*probability.shape, 2)
            or columns.ndim != 4 or not 0 <= warmup < columns.shape[1]):
        raise ValueError("moment inputs must have matching sequence, time and target axes")
    if (not all(np.isfinite(v).all() for v in (columns, labels, probability))
            or np.any(probability < 0) or np.any(probability > 1)):
        raise ValueError("finite inputs and probabilities in [0,1] are required")
    weight = np.abs(labels.astype(np.float32).clip(-2, 2)) * (probability.astype(np.float32)[..., None] + .05)
    weight = weight[:, warmup:].astype(np.float64)
    values = columns[:, warmup:].astype(np.float64)
    # Small batched matrix products accumulate each sequence independently.
    mass, sums, cross = [], [], []
    for target in range(2):
        v, w = values[:, :, target], weight[:, :, target]
        mass.append(w.sum(1))
        sums.append((v * w[..., None]).sum(1))
        cross.append(v.swapaxes(1, 2) @ (v * w[..., None]))
    return np.stack(mass, 1), np.stack(sums, 1), np.stack(cross, 1)


@torch.inference_mode()
def raw_predictions(models, x, device, chunk=1000):
    result = np.empty((*x.shape[:2], 2, len(models)), np.float32)
    tensor = torch.from_numpy(np.ascontiguousarray(x)).to(device=device, dtype=torch.float32)
    for index, model in enumerate(models):
        state = None
        for start in range(0, x.shape[1], chunk):
            pred, state = model(tensor[:, start:start + chunk], state)
            result[:, start:start + chunk, :, index] = pred.float().cpu().numpy()
    return result


def replay_controls(models, x, original, extracted, device):
    first = raw_predictions(models, x, device)
    repeated = raw_predictions(models, x, device)
    singleton = np.concatenate([raw_predictions(models, row[None], device) for row in x])
    errors, numerical = {}, np.zeros(2)
    for name, value in (("extraction_batch", extracted), ("repeat", repeated), ("singleton", singleton)):
        raw_error = value.astype(np.float64) - first
        packet_error = teacher_columns(value, original).astype(np.float64) - teacher_columns(first, original)
        raw_rms = np.sqrt(np.mean(raw_error ** 2, axis=(0, 1))).max(-1)
        packet_rms = np.sqrt(np.mean(packet_error ** 2, axis=(0, 1))).max(-1)
        numerical = np.maximum(numerical, np.maximum(raw_rms, packet_rms))
        errors[name] = {"raw_max_abs": float(np.abs(raw_error).max()),
                        "raw_rms_by_target": raw_rms.tolist(), "packet_rms_by_target": packet_rms.tolist()}
    return {"pass": all(v["raw_max_abs"] <= 2e-5 for v in errors.values()),
            "comparisons": errors, "numerical_error": numerical.tolist()}


def fingerprint(model):
    digest = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_models(run_root, device):
    models, provenance, recipes = [], {}, []
    for name in (*TEACHERS, *STUDENTS):
        path = run_root / name / "last.pt"
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = SeqModel(ModelConfig.from_json(ck["config"])).to(device).eval()
        model.load_state_dict(ck["state_dict"], strict=True)
        meta = path.with_name("meta.json")
        recipe = json.loads(meta.read_text())["args"]
        models.append(model)
        recipes.append(recipe)
        provenance[name] = {"path": str(path), "sha256": sha256(path), "meta_sha256": sha256(meta),
                            "recipe": recipe, "config": json.loads(ck["config"]),
                            "state_fingerprint": fingerprint(model)}
    keys = ("epochs", "batch", "chunk", "lr", "wd", "warmup_frac", "clip", "loss", "holdout",
            "row_weight", "row_floor", "p_name", "distill_alpha", "distill_weight", "amp")
    for seed in range(3):
        a, b = 2 + 2 * seed, 3 + 2 * seed
        if models[a].cfg != models[b].cfg or any(recipes[a][key] != recipes[b][key] for key in keys):
            raise ValueError("paired student configuration or training recipe differs")
        if any(not torch.equal(value, dict(models[b].named_buffers())[key])
               for key, value in models[a].named_buffers()):
            raise ValueError("paired feature normalization buffers differ")
        for index, teacher in ((a, "ENS6"), (b, "ENS6R")):
            recipe = recipes[index]
            if (recipe["seed"] != seed or recipe["distill"] != teacher or recipe["distill_alpha"] != 1
                    or recipe["distill_weight"] != "label" or recipe["loss"] != "mse"
                    or recipe["row_floor"] != .05 or recipe["row_weight"] != 1 or recipe["p_name"] != "P3"
                    or recipe.get("train_on_valid") or recipe.get("init") or recipe.get("no_train_data")
                    or recipe.get("bag_frac") or recipe.get("max_train")):
                raise ValueError("requires the original paired train-only ENS6/ENS6R recipe")
    if any(recipe["holdout"] != recipes[2]["holdout"] for recipe in recipes[2:]):
        raise ValueError("student fitting populations differ")
    return models, provenance, recipes[2]["holdout"]


def extract(models, readers, cohorts, chains, device):
    moments, controls = [], None
    for cohort, ids in enumerate(cohorts):
        parts = [[], [], []]
        for start in range(0, len(ids), 64):
            selected = ids[start:start + 64]
            batch = {}
            for name, reader in readers.items():
                batch[name] = np.empty((len(selected), *reader.shape[1:]), reader.dtype)
                reader.read_into(batch[name], selected)
            raw = raw_predictions(models, batch["X"], device)
            if controls is None:
                controls = replay_controls(models, batch["X"][:2], batch["ENS6"][:2], raw[:2], device)
            values = joint_moments(teacher_columns(raw, batch["ENS6"]), batch["Y"], batch["P3"])
            for destination, value in zip(parts, values):
                destination.append(value)
            print(json.dumps({"cohort": cohort, "sequences_done": start + len(selected)}), flush=True)
        moments.append(tuple(np.concatenate(part) for part in parts))
    summaries = [summarize(*values) for values in moments]
    intervals = [bootstrap(*values, chains[ids], replicates=1000, seed=20261029)
                 for values, ids in zip(moments, cohorts)]
    gate = evaluate_gate(summaries, controls["numerical_error"])
    if not controls["pass"]:
        gate = {"passed": False, "reason": "failed replay controls", "diagnostic_gate": gate}
    return {"cohorts": summaries, "bootstrap": intervals, "controls": controls, "gate": gate}, moments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--run-root", type=Path, default=Path("runs"))
    parser.add_argument("--chains", type=Path, default=Path("runs/probes/chain_ids_m2.npy"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    vectors = args.out.with_suffix(".moments.npz")
    if args.out.suffix != ".json" or args.out.exists() or vectors.exists():
        parser.error("choose new .json and companion .moments.npz output paths")
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
        torch.cuda.set_per_process_memory_fraction(.3, device)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    started = time.monotonic()
    models, provenance, holdout = load_models(args.run_root, device)
    readers = {}
    try:
        for name in ("X", "Y", "P3", "ENS6"):
            readers[name] = _Array(args.data / "train" / f"{name}.npy", drop_cache=name == "X")
        fitting, _ = holdout_split(readers["X"].shape[0], holdout, seed=0)
        chains = np.load(args.chains)[:readers["X"].shape[0]]
        cohorts = select_cohorts(fitting, chains)
        expected = ("ad4d37a835ecba89e5d2d426095fa2db823d4ec750805c923befe6d39c23c0df",
                    "5f45ee40f3b11c8c11066162b8276303935117adbb57f933b017b4e36d2bfa9e")
        if holdout != 400 or len(fitting) != 10207 or tuple(
                hashlib.sha256(ids.tobytes()).hexdigest() for ids in cohorts) != expected:
            raise ValueError("fitting cohorts differ from the predeclared protocol")
        report, moments = extract(models, readers, cohorts, chains, device)
        report["data"] = {name: {"path": str(args.data / "train" / f"{name}.npy"),
                                 "shape": reader.shape, "dtype": str(reader.dtype),
                                 "mtime_ns": (args.data / "train" / f"{name}.npy").stat().st_mtime_ns}
                          for name, reader in readers.items()}
    finally:
        for reader in readers.values():
            os.close(reader.fd)
    unchanged = all(fingerprint(model) == provenance[name]["state_fingerprint"]
                    for name, model in zip((*TEACHERS, *STUDENTS), models))
    if not unchanged:
        raise RuntimeError("frozen extraction mutated a model")
    report.update(git=git_sha(), status="complete" if report["controls"]["pass"] else "controls_failed",
                  models=provenance, parameters_unchanged=True, chains_sha256=sha256(args.chains),
                  cohort_indices=[ids.tolist() for ids in cohorts],
                  cohort_hashes=[hashlib.sha256(ids.tobytes()).hexdigest() for ids in cohorts],
                  seconds=time.monotonic() - started,
                  limitations=["Fitting sequences only; no generalization or score gain is measured.",
                               "Reconstructed teacher packet can differ at fp16 rounding boundaries.",
                               "Observed chain IDs cannot exclude every dependence.",
                               "A failed fixed-recipe transfer is not a universal capacity limit."])
    if device.type == "cuda":
        report["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with vectors.open("xb") as output:
        np.savez_compressed(output, **{f"cohort{i}_{name}": value for i, values in enumerate(moments)
                                      for name, value in zip(("mass", "sums", "cross"), values)})
    report.update(moments_path=str(vectors), moments_sha256=sha256(vectors))
    with args.out.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps({"status": report["status"], "gate": report["gate"], "out": str(args.out)}), flush=True)
    if not report["controls"]["pass"]:
        raise RuntimeError("replay controls failed; evidence retained")


if __name__ == "__main__":
    main()
