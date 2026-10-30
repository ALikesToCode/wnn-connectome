"""Execute the preregistered frozen-state incremental next-i0-event probe once."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from connectome.data import ROOT, WARMUP
from connectome.next_event_data import (
    SEED,
    digest,
    evaluation_masks,
    event_targets,
    fit_axis,
    fitting_samples,
    frozen_states,
    next_events,
    partitions,
)
from connectome.next_event_learning import (
    fit_probe,
    fold_assignments,
    permute_features,
    predict_probe,
)
from connectome.next_event_statistics import decision, loss_sums, summarize
from connectome.train import VALID_B
from scripts.gbdt_features import causal_features, feature_names
from scripts.student_anatomy import load

PROTOCOL = Path("RESEARCH_20261030_NEXT_EVENT.md")
RUN = "gru128_ens6_e6"
CHAIN_PATH = Path("runs/probes/chain_ids_m2.npy")
COHORT_PATH = Path("runs/r12_input_pretraining/cohort.json")
SOURCE_PATHS = (
    PROTOCOL, Path(__file__), Path("connectome/next_event_data.py"),
    Path("connectome/next_event_learning.py"), Path("connectome/next_event_statistics.py"),
    Path("scripts/gbdt_features.py"), Path("scripts/layer_probe.py"),
    Path("scripts/student_anatomy.py"), Path("connectome/model.py"),
    Path("connectome/data.py"), Path("connectome/train.py"),
    Path(f"runs/{RUN}/last.pt"), Path(f"runs/{RUN}/meta.json"), CHAIN_PATH, COHORT_PATH,
    Path("runs/probes/train_tick.npy"), Path("runs/probes/valid_tick.npy"),
)


def save_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def source_receipt():
    return {str(path): digest(path) for path in SOURCE_PATHS}


def build_targets(data, grams, fit_ids):
    """Axis fitting is repeated without the held inner chains, before readout CV."""
    folds = fold_assignments(data["chains"])
    sequence_fold = {}
    for sid, fold in zip(data["sequence"], folds):
        if sid in sequence_fold and sequence_fold[sid] != fold:
            raise ValueError("sequence was split across folds")
        sequence_fold[int(sid)] = int(fold)
    if len(sequence_fold) != len(fit_ids):
        raise ValueError("each fitting sequence must contribute an observed sampled row")
    ordered = np.array([sequence_fold[int(sid)] for sid in fit_ids])
    axis, receipt = fit_axis(grams, np.arange(len(fit_ids)))
    targets = event_targets(data["jumps"], axis)
    fold_targets, axes, receipts = {}, {"full": axis}, {"full": receipt}
    for fold in range(3):
        inner_axis, inner_receipt = fit_axis(grams, np.flatnonzero(ordered != fold))
        fold_targets[fold] = event_targets(data["jumps"], inner_axis)
        axes[f"fold{fold}"] = inner_axis
        inner_receipt["fit_global_sequence_ids"] = fit_ids[np.asarray(inner_receipt["fit_sequence_positions"])].tolist()
        receipts[f"fold{fold}"] = inner_receipt
    receipt["fit_global_sequence_ids"] = fit_ids[np.asarray(receipt["fit_sequence_positions"])].tolist()
    return targets, fold_targets, axes, receipts


def evaluate_cohort(model, bundle, axis, split_name, ids, chains, offset, device):
    """Full sequences, including warmup/censored rows, reach every arm before masking."""
    x_array = np.load(ROOT / split_name / "X.npy", mmap_mode="r")
    mask_array = np.load(ROOT / split_name / "M.npy", mmap_mode="r")
    tick = np.load(f"runs/probes/{split_name}_tick.npy", allow_pickle=False)
    qs = np.array([.125433, .241330, .468536, .656868])
    counts, sums, populations, permutation = [], [], [], []
    strata = None
    for i, sid in enumerate(ids):
        x = np.asarray(x_array[sid])
        state = frozen_states(model, x, device)
        features = causal_features(x)[0]
        sequence = np.full(len(x), sid + offset, np.int64)
        prediction = predict_probe(bundle, state, features, sequence, device=device)
        _, receipt = permute_features(features, sequence, seed=SEED + 1)
        permutation.append(receipt)
        events = next_events(x)
        cls = int(np.abs(qs - tick[sid]).argmin())
        masks = evaluation_masks(events, cls, mask_array[sid])
        if strata is None:
            strata = tuple(masks)
        targets = event_targets(events.jumps, axis)
        exact_zero = targets[:, 1] == 0
        targets[:, 1] = (targets[:, 1] - bundle["size_mean"]) / bundle["size_scale"]
        count, total = loss_sums(targets, prediction, masks)
        counts.append(count)
        sums.append(total)
        post = np.arange(len(x)) >= WARMUP
        primary = post & events.quiet & (cls == 3)
        populations.append([int(post.sum()), int((post & events.observed).sum()),
                            int((post & ~events.observed).sum()), int(primary.sum()),
                            int((primary & events.observed).sum()),
                            int((primary & ~events.observed).sum()),
                            int((post & events.observed & exact_zero).sum())])
        if (i + 1) % 40 == 0 or i + 1 == len(ids):
            print(f"{split_name} evaluation {i + 1}/{len(ids)}", flush=True)
    unique, group = np.unique(chains[offset + ids], return_inverse=True)
    chain_counts = np.zeros((len(unique), len(strata)), np.int64)
    chain_sums = np.zeros((len(unique), len(strata), 4, 2), np.float64)
    np.add.at(chain_counts, group, counts)
    np.add.at(chain_sums, group, sums)
    report = summarize(chain_counts, chain_sums, strata)
    report.update(sequences=len(ids), chains=len(unique), split=split_name,
                  population=dict(zip(("post_warmup", "observed", "right_censored",
                                       "quiet_class3", "quiet_class3_observed",
                                       "quiet_class3_censored", "exact_zero_projected_jump"),
                                      np.sum(populations, axis=0).tolist())),
                  permutation=permutation)
    arrays = {"ids": ids, "chains": unique, "counts": chain_counts, "loss_sums": chain_sums,
              "sequence_counts": np.asarray(counts), "sequence_loss_sums": np.asarray(sums),
              "population_counts": np.asarray(populations), "strata": np.asarray(strata)}
    return report, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/next_event_20261030"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    sources = source_receipt()
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.15)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    chains = np.load(CHAIN_PATH, allow_pickle=False)
    arrays = {name: np.load(ROOT / name / "X.npy", mmap_mode="r") for name in ("train", "valid")}
    n_train, n_valid = (len(arrays[name]) for name in ("train", "valid"))
    reserved = json.loads(COHORT_PATH.read_text())["reserved_ids"]
    partition = partitions(chains, n_train, n_valid, VALID_B, reserved)
    partition.update(source_sha256=sources,
                     dimensions={name: list(values.shape) for name, values in arrays.items()},
                     seq_ix_sha256={name: digest(ROOT / name / "seq_ix.npy") for name in arrays},
                     input_headers={name: {"dtype": str(values.dtype), "bytes": values.nbytes}
                                    for name, values in arrays.items()},
                     git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    save_json(args.out / "partitions.json", partition)
    print(json.dumps({"phase": "partition", "counts": {key: len(partition[key]) for key in ("fit_A", "B", "holdout", "reserved")},
                      "chain_counts": partition["chain_counts"]}), flush=True)
    model = load(RUN, torch.device(args.device))
    ids = np.asarray(partition["fit_A"], dtype=np.int64)
    fit, grams, collection = fitting_samples(model, arrays["valid"], ids, chains[n_train:],
                                             args.device, sequence_offset=n_train)
    global_ids = ids + n_train
    targets, fold_targets, axes, axis_receipts = build_targets(fit, grams, global_ids)
    bundle = fit_probe(*(fit[key] for key in ("state", "features")), targets,
                       fit["chains"], fit["sequence"], device=args.device, fold_targets=fold_targets)
    with (args.out / "fit.pt").open("xb") as stream:
        torch.save({"bundle": bundle, "axes": axes, "source_sha256": sources}, stream)
    save_json(args.out / "fit.json", {"selection": bundle["selection"], "collection": collection,
                                     "axis_receipts": axis_receipts, "axes": {key: value.tolist() for key, value in axes.items()},
                                     "size_mean": bundle["size_mean"], "size_scale": bundle["size_scale"],
                                     "features": feature_names(), "state_width": fit["state"].shape[1],
                                     "permutation": bundle["permutation"], "axis_mode": bundle["axis_mode"],
                                     "fit_sha256": digest(args.out / "fit.pt"),
                                     "folds_sha256": hashlib.sha256(bundle["folds"].astype('<i8').tobytes()).hexdigest()})
    del fit, grams, targets, fold_targets
    reports, archives = {}, {}
    for label, split, offset in (("B", "valid", n_train), ("holdout", "train", 0)):
        report, values = evaluate_cohort(model, bundle, axes["full"], split,
                                         np.asarray(partition[label], np.int64), chains, offset, args.device)
        reports[label] = report
        archives.update({f"{label}_{key}": value for key, value in values.items()})
        save_json(args.out / f"{label}.json", report)
        print(json.dumps({"phase": label, "primary": report["primary"], "population": report["population"]}), flush=True)
    if source_receipt() != sources:
        raise RuntimeError("probe sources changed during experiment")
    with (args.out / "losses.npz").open("xb") as stream:
        np.savez_compressed(stream, **archives)
    result = {"decision": decision(reports), "reports": reports, "sources": sources,
              "fit_sha256": digest(args.out / "fit.pt"), "losses_sha256": digest(args.out / "losses.npz"),
              "partitions_sha256": digest(args.out / "partitions.json"),
              "elapsed_seconds": time.monotonic() - started,
              "limitations": ["Research-exposed cohorts and known chains only.",
                              "Finite sampled-fit feature/learner test, not a causal upper bound.",
                              "No downstream target, transfer, nested training or submission claim."]}
    save_json(args.out / "result.json", result)
    print(json.dumps({"decision": result["decision"], "elapsed_seconds": result["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
