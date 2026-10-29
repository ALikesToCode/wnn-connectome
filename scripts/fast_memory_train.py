"""Run the fixed R13 adapter fits, then evaluate both unseen adapter cohorts once."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from connectome.fast_memory import FastMemory
from connectome.fast_memory_evaluation import (
    ARMS,
    MODES,
    collect_moments,
    finite_json,
    joint_decision,
    summarize,
    tensor_batch,
)
from connectome.train import weighted_mse
from scripts import fast_memory_data as data

SOURCE_FILES = ("scripts/fast_memory_train.py", "connectome/fast_memory_evaluation.py",
                "connectome/fast_memory.py", "connectome/input_prediction_metrics.py",
                "connectome/train.py")
RECIPE = {"rank": 8, "epochs": 6, "batch": 64, "seed": 0, "lr": .002, "wd": .0001,
          "betas": [.9, .99], "clip": 1., "dtype": "float32", "tf32": False}
FIT_MODES = {"delta": "delta", "memory": "hebbian"}


def source_hashes():
    return {name: data.digest(data.REPO / name) for name in SOURCE_FILES}


def state_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(array.dtype.str.encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def validate_role(directory, role, plan, provenance):
    arrays, meta = data.load_cache(directory)
    entry = plan["roles"][role]
    if (any(meta.get(key) != value for key, value in provenance.items())
            or meta.get("role") != role or meta.get("sequence_ids") != entry["ids"]
            or meta.get("sequence_chains") != entry["chains"]
            or meta.get("inclusion_weight") != entry["inclusion_weight"]):
        raise ValueError(f"{role} cache provenance differs from the immutable plan")
    ids = np.repeat(entry["ids"], [len(starts) for starts in entry["starts"]])
    starts = np.concatenate(entry["starts"])
    rows = starts[:, None] + np.arange(data.WINDOW)
    expected_mask = (rows >= data.WARMUP) & (rows < data.T)
    if (not np.array_equal(arrays["ids"], ids) or not np.array_equal(arrays["starts"], starts)
            or not np.array_equal(arrays["mask"], expected_mask)
            or meta.get("windows") != len(ids) or meta.get("scored_rows") != int(expected_mask.sum())):
        raise ValueError(f"{role} cache window identities or padding/warmup masks differ")
    return arrays, meta


def prepare(plan_path, benchmark_path, cache_path):
    benchmark = data.require_benchmark(benchmark_path)
    plan = data.load_plan(plan_path)
    provenance = {"schema_version": 1, "experiment": "r13_fast_memory",
                  "plan": {"path": str(Path(plan_path).resolve()), "sha256": data.digest(plan_path)},
                  "benchmark": benchmark, "protocol_sha256": data.digest(data.PROTOCOL),
                  "source_sha256": data.source_hashes(),
                  "checkpoint": {"path": str(data.BASE), "sha256": data.digest(data.BASE)}}
    cache_path = Path(cache_path)
    root_meta = json.loads((cache_path / "meta.json").read_text())
    if (any(root_meta.get(key) != value for key, value in provenance.items())
            or root_meta.get("complete") is not True or set(root_meta.get("roles", {})) != set(data.ROLES)):
        raise ValueError("cache collection is incomplete or has stale source/model/plan provenance")
    roles = {}
    for role in data.ROLES:
        path = cache_path / role / "meta.json"
        if data.digest(path) != root_meta["roles"][role]:
            raise ValueError(f"{role} cache metadata hash differs")
        _, meta = validate_role(cache_path / role, role, plan, provenance)
        roles[role] = {"path": str((cache_path / role).resolve()), "meta_sha256": data.digest(path),
                       "metadata": meta}
    return {"plan": plan, "cache_provenance": provenance, "roles": roles,
            "cache_root": {"path": str(cache_path.resolve()), "meta_sha256": data.digest(cache_path / "meta.json")},
            "training_source_sha256": source_hashes()}


def load_verified_role(prepared, role):
    receipt = prepared["roles"][role]
    if (data.digest(Path(receipt["path"]) / "meta.json") != receipt["meta_sha256"]
            or source_hashes() != prepared["training_source_sha256"]
            or data.source_hashes() != prepared["cache_provenance"]["source_sha256"]
            or data.digest(data.BASE) != prepared["cache_provenance"]["checkpoint"]["sha256"]):
        raise ValueError("fixed training sources, checkpoint or cache metadata changed")
    return validate_role(receipt["path"], role, prepared["plan"], prepared["cache_provenance"])[0]


def target_loss(adapter, values):
    prediction = values["base"] + adapter(values["features"])
    weight = ((values["p3"] + .05) * values["mask"]).unsqueeze(-1)
    loss = weighted_mse(prediction, values["y"], row_w=weight)
    if not torch.isfinite(loss):
        raise ValueError("nonfinite adapter loss")
    return loss


def train_arm(arrays, initial, directory, mode, provenance, device, *, epochs=6, batch=64):
    """Internal CPU tests may shorten epochs/batches; the public runner fixes both."""
    directory = Path(directory)
    count = len(arrays["ids"])
    if mode not in FIT_MODES or count < batch or count % batch:
        raise ValueError("a fixed adapter mode and complete fitting batches are required")
    directory.mkdir(exist_ok=False)
    model = FastMemory(FIT_MODES[mode], rank=8).to(device=device, dtype=torch.float32)
    model.load_state_dict(initial, strict=True)
    initial_hash = state_digest(model.state_dict())
    if initial_hash != state_digest(initial):
        raise ValueError("adapter initialization differs")
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001, betas=(.9, .99))
    rng, steps, orders = np.random.default_rng(0), 0, []
    started = time.monotonic()
    with (directory / "log.jsonl").open("x") as log:
        for epoch in range(epochs):
            order = rng.permutation(count)
            orders.append(hashlib.sha256(order.astype("<i8").tobytes()).hexdigest())
            epoch_start, losses = time.monotonic(), []
            model.train()
            for start in range(0, count, batch):
                values = tensor_batch(arrays, order[start:start + batch], device)
                optimizer.zero_grad(set_to_none=True)
                loss = target_loss(model, values)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach()))
                steps += 1
            record = {"epoch": epoch, "mean_batch_loss": float(np.mean(losses)),
                      "steps": steps, "seconds": time.monotonic() - epoch_start}
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            print(json.dumps({"run": directory.name, **record}), flush=True)
    if steps != epochs * (count // batch):
        raise ValueError("adapter optimizer step count differs")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    recipe = {**RECIPE, "epochs": epochs, "batch": batch}
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    checkpoint = {"state_dict": state, "mode": FIT_MODES[mode], "rank": 8,
                  "recipe": recipe, "optimizer_steps": steps,
                  "initial_state_sha256": initial_hash, "provenance": provenance}
    torch.save(checkpoint, directory / "last.pt")
    meta = {**checkpoint, "state_dict": None, "state_sha256": state_digest(state),
            "checkpoint_sha256": data.digest(directory / "last.pt"),
            "batch_order_sha256": orders, "seconds": time.monotonic() - started,
            "log_sha256": data.digest(directory / "log.jsonl")}
    with (directory / "meta.json").open("x") as output:
        json.dump(meta, output, indent=2, allow_nan=False)
        output.write("\n")
    return meta


def load_final(directory, mode, provenance, initial_hash):
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text())
    checkpoint = torch.load(directory / "last.pt", map_location="cpu", weights_only=True)
    if (meta.get("recipe") != RECIPE or meta.get("mode") != FIT_MODES[mode]
            or meta.get("optimizer_steps") != 96 or meta.get("provenance") != provenance
            or meta.get("initial_state_sha256") != initial_hash
            or meta.get("checkpoint_sha256") != data.digest(directory / "last.pt")
            or meta.get("log_sha256") != data.digest(directory / "log.jsonl")):
        raise ValueError("final adapter checkpoint does not match its fixed run")
    for key in ("recipe", "mode", "rank", "optimizer_steps", "initial_state_sha256", "provenance"):
        if checkpoint.get(key) != meta.get(key):
            raise ValueError("checkpoint and run metadata disagree")
    records = [json.loads(row) for row in (directory / "log.jsonl").read_text().splitlines()]
    if (len(records) != 6 or [row.get("epoch") for row in records] != list(range(6))
            or records[-1].get("steps") != 96
            or not all(np.isfinite(row.get("mean_batch_loss", np.nan)) for row in records)):
        raise ValueError("final adapter lacks its complete six-epoch log")
    model = FastMemory(FIT_MODES[mode], rank=8)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if (any(not torch.isfinite(value).all() for value in model.state_dict().values())
            or state_digest(model.state_dict()) != meta.get("state_sha256")):
        raise ValueError("adapter state is nonfinite or differs from its receipt")
    return model


def execute(prepared, out, device):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    initial = FastMemory("delta", rank=8).state_dict()
    initial_hash = state_digest(initial)
    torch.save({"state_dict": initial, "rank": 8, "seed": 0}, out / "initial.pt")
    provenance, run_receipts = {}, {}
    for fit in ("fit0", "fit1"):
        arrays = load_verified_role(prepared, fit)
        if len(arrays["ids"]) != 1024:
            raise ValueError("the fixed fit must contain 1024 windows")
        for mode in FIT_MODES:
            role = f"{fit}_{mode}"
            provenance[role] = {"cache": prepared["roles"][fit],
                                "source_sha256": prepared["training_source_sha256"]}
            run_receipts[role] = train_arm(arrays, initial, out / role, mode, provenance[role], device)
    if any(value["optimizer_steps"] != 96 or value["initial_state_sha256"] != initial_hash
           for value in run_receipts.values()):
        raise ValueError("fixed runs disagree on initialization or completed update count")
    if len({tuple(value["batch_order_sha256"]) for value in run_receipts.values()}) != 1:
        raise ValueError("fixed runs did not share identical epoch batch orders")
    # Load all four final models before any evaluation feature/label tensor is used.
    models = {role: load_final(out / role, role.split("_", 1)[1], provenance[role], initial_hash)
              for role in run_receipts}
    summaries, moments, ids, chains = {}, [], [], []
    for index in range(2):
        role = f"eval{index}"
        arrays = load_verified_role(prepared, role)
        entry = prepared["plan"]["roles"][role]
        pair = {mode: models[f"fit{index}_{mode}"] for mode in FIT_MODES}
        result = collect_moments(arrays, pair, entry["ids"], entry["inclusion_weight"], device)
        summaries[role] = summarize(result, entry["chains"])
        moments.append(result)
        ids.append(entry["ids"])
        chains.append(entry["chains"])
    gates = joint_decision(summaries)
    npz_path = out / "evaluation.npz"
    with npz_path.open("xb") as output:
        np.savez_compressed(output, moments=np.stack(moments), ids=np.asarray(ids), chains=np.asarray(chains),
                            arms=np.asarray(ARMS), modes=np.asarray(MODES), cohorts=np.asarray(["eval0", "eval1"]))
    result = {"schema_version": 1, "experiment": "r13_fast_memory", "phase": "existence",
              "passed": gates["passed"], "gates": gates, "statistics": summaries,
              "recipe": RECIPE, "initial_state_sha256": initial_hash, "runs": run_receipts,
              "cache": prepared, "moments": {"path": str(npz_path.resolve()), "sha256": data.digest(npz_path)},
              "limitation": "Adapter cohorts are disjoint; the frozen base previously fitted these sequences."}
    with (out / "evaluation.json").open("x") as output:
        json.dump(finite_json(result), output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps({"passed": result["passed"], "gates": gates, "out": str(out / "evaluation.json")}))
    return result


def run(args):
    out = Path(args.out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"refuse existing experiment directory: {out}")
    prepared = prepare(args.plan, args.benchmark, args.cache)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.30)
    return execute(prepared, out, torch.device("cuda"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
