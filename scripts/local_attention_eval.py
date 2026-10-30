"""Evaluate final joint-attention fits without selecting epochs or variants."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from connectome import local_attention_experiment as experiment
from connectome.data import WARMUP, Prefetcher, Split
from connectome.input_prediction_metrics import sequence_moments
from connectome.local_attention_metrics import (
    ARMS,
    MODES,
    decision_gates,
    paired_summary,
)
from scripts.input_pretrain_eval import finite_json


@torch.no_grad()
def collect(model, split, ids, device, batch=16, chunk=1000):
    model = model.to(device=device, dtype=torch.float32).eval()
    batches = [ids[start:start + batch] for start in range(0, len(ids), batch)]
    result = []
    for x, y, _mask, p3 in Prefetcher(split, batches, depth=1, with_p=True, reuse=True):
        x, state = x.to(device, non_blocking=True), None
        totals = torch.zeros(2, len(x), 6, 2, dtype=torch.float64, device=device)
        for start in range(0, x.shape[1], chunk):
            prediction, state = model(x[:, start:start + chunk], state)
            lo, hi = max(start, WARMUP), min(start + chunk, x.shape[1])
            if lo >= hi:
                continue
            target = y[:, lo:hi].to(device, non_blocking=True)
            weights = p3[:, lo:hi].to(device, non_blocking=True)
            prediction = prediction[:, lo - start:hi - start]
            totals[0] += sequence_moments(target, prediction, weights)
            totals[1] += sequence_moments(target, prediction)
        result.append(totals.cpu().numpy())
    return np.concatenate(result, axis=1)


def checkpoints_for(cohort, seeds, sources):
    checkpoints, receipts = {}, {}
    for seed in seeds:
        orders = []
        for arm in ARMS:
            role = f"{arm}_s{seed}"
            checkpoints[role], receipts[role] = experiment.validate_final(arm, seed, cohort, sources)
            log = (experiment.role_directory(arm, seed) / "log.jsonl").read_text()
            orders.append([json.loads(line)["batch_order_sha256"] for line in log.splitlines()])
        if any(order != orders[0] for order in orders[1:]):
            raise ValueError("matched arms received different batch orders")
    return checkpoints, receipts


def summarize(moments, chains, seeds, unlinked, phase):
    full = paired_summary(moments, chains, seeds)
    isolated = paired_summary(moments[:, :, :, unlinked], chains[unlinked], seeds)
    return full, isolated, decision_gates(full, phase, isolated)


def verify_screen(cohort, sources):
    """Reconstruct the pass before any reserved rows or confirmation fits are opened."""
    path = experiment.DIRECTORY / "screen.json"
    receipt = json.loads(path.read_text())
    ids, seeds, chains, unlinked = experiment.cohort_selection(cohort, "screen")
    _, checkpoints = checkpoints_for(cohort, seeds, sources)
    if (receipt.get("experiment") != experiment.EXPERIMENT or receipt.get("phase") != "screen"
            or receipt.get("passed") is not True or receipt.get("sources") != sources
            or receipt.get("checkpoints") != checkpoints
            or receipt.get("cohort_sha256") != experiment.COHORT_SHA256):
        raise ValueError("screen receipt is failed, stale or from another experiment")
    npz_path = path.with_suffix(".npz")
    if experiment.digest(npz_path) != receipt.get("moments_sha256"):
        raise ValueError("screen moment archive changed")
    with np.load(npz_path, allow_pickle=False) as saved:
        expected = {"ids": ids, "chains": chains, "unlinked": unlinked,
                    "seeds": seeds, "arms": ARMS, "modes": MODES}
        if any(not np.array_equal(saved[name], value) for name, value in expected.items()):
            raise ValueError("screen moment identities differ")
        full, isolated, gates = summarize(saved["moments"], chains, seeds, unlinked, "screen")
    if (not gates["passed"] or gates != receipt.get("gates")
            or finite_json(full) != receipt.get("statistics")
            or finite_json(isolated) != receipt.get("unlinked_statistics")):
        raise ValueError("screen statistics do not reconstruct as a pass")
    return {"path": str(path), "sha256": experiment.digest(path)}


def evaluate(phase):
    path = experiment.DIRECTORY / f"{phase}.json"
    npz_path = path.with_suffix(".npz")
    if path.exists() or npz_path.exists():
        raise FileExistsError("preserve the existing evaluation; no repeated screen")
    torch.set_num_threads(2)
    cohort = experiment.load_fixed_cohort(experiment.COHORT_PATH)
    sources = experiment.sources()
    screen = verify_screen(cohort, sources) if phase == "confirm" else None
    ids, seeds, chains, unlinked = experiment.cohort_selection(cohort, phase)
    checkpoints, receipts = checkpoints_for(cohort, seeds, sources)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.45)
    device = torch.device("cuda")
    split = Split("train", "P3")
    started, values = time.monotonic(), []
    for seed in seeds:
        arms = []
        for arm in ARMS:
            model = experiment.load_model(checkpoints[f"{arm}_s{seed}"])
            arms.append(collect(model, split, ids, device))
            del model
        values.append(np.stack(arms))
    moments = np.stack(values)
    full, isolated, gates = summarize(moments, chains, seeds, unlinked, phase)
    if sources != experiment.sources():
        raise ValueError("source bytes changed during evaluation")
    with npz_path.open("xb") as stream:
        np.savez_compressed(stream, moments=moments, ids=ids, chains=chains, seeds=seeds,
                            arms=ARMS, modes=MODES, unlinked=unlinked)
    receipt = {"experiment": experiment.EXPERIMENT, "phase": phase, "passed": gates["passed"],
               "gates": gates, "sources": sources, "cohort_sha256": experiment.COHORT_SHA256,
               "checkpoints": receipts, "statistics": finite_json(full),
               "unlinked_statistics": finite_json(isolated), "screen": screen,
               "moments_sha256": experiment.digest(npz_path), "seconds": time.monotonic() - started}
    experiment.write_json(path, receipt)
    print(json.dumps({"phase": phase, "gates": gates, "statistics": receipt["statistics"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("screen", "confirm"))
    evaluate(parser.parse_args().phase)


if __name__ == "__main__":
    main()
