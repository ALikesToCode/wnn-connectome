"""Prepare matched fresh initializations without opening sequence row data."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from connectome import boundary_norm_experiment as experiment
from connectome.model import SeqModel


def source_state(cohort):
    checkpoint = torch.load(experiment.SOURCE, map_location="cpu", weights_only=False)
    experiment.validate_checkpoint(checkpoint, cohort, "base")
    metadata = json.loads(experiment.SOURCE_META.read_text())
    if (metadata.get("initial_sha256") != experiment.digest(experiment.SOURCE)
            or metadata.get("args", {}).get("seed") != 0
            or metadata.get("feature_statistics_ids") != cohort.fit_ids[:48].tolist()
            or metadata.get("research_cohort") != cohort.receipt):
        raise ValueError("initial source provenance or fitting-only feature statistics differ")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        fresh = SeqModel(experiment.fixed_config("base"))
    state = checkpoint["state_dict"]
    if any(not torch.equal(parameter.detach(), state[name]) for name, parameter in fresh.named_parameters()):
        raise ValueError("source checkpoint parameters are not the fresh seed-zero initialization")
    return state


def shared_state(source, seed):
    if type(seed) is not int or seed not in (0, 1, 2):
        raise ValueError("only model seeds 0, 1 and 2 are prescribed")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        fresh = SeqModel(experiment.fixed_config("base"))
    state = fresh.state_dict()
    if set(source) != set(state):
        raise ValueError("source state does not match the ordinary model")
    for name, buffer in fresh.named_buffers():
        if buffer.shape != source[name].shape or buffer.dtype != source[name].dtype:
            raise ValueError("source feature-buffer shape or dtype differs")
        state[name] = source[name].detach().clone()
    if seed == 0 and any(not torch.equal(value, source[name]) for name, value in state.items()):
        raise ValueError("shared seed-zero weights differ from the source initialization")
    return state


def make_initializers(source, seed, cohort, sources):
    shared = shared_state(source, seed)
    result = {}
    baseline_params = sum(parameter.numel() for parameter in SeqModel(experiment.fixed_config("base")).parameters())
    common_hash = experiment.state_digest(shared)
    for arm in experiment.ARMS:
        model = SeqModel(experiment.fixed_config(arm))
        extra = set(model.state_dict()) - set(shared)
        expected = ({f"boundary_norms.{i}.{name}" for i in range(2) for name in ("weight", "bias")}
                    if arm != "base" else set())
        loaded = model.load_state_dict(shared, strict=False)
        if set(loaded.missing_keys) != expected or loaded.unexpected_keys or extra != expected:
            raise ValueError("normalization introduces unexpected state keys")
        state = model.state_dict()
        if any(not torch.equal(state[name], value) for name, value in shared.items()):
            raise ValueError("shared initial weights were modified")
        for name in expected:
            reference = torch.ones_like(state[name]) if name.endswith("weight") else torch.zeros_like(state[name])
            if not torch.equal(state[name], reference):
                raise ValueError("boundary affine parameters are not initialized to identity")
        parameters = sum(parameter.numel() for parameter in model.parameters())
        if parameters != baseline_params + (512 if arm != "base" else 0):
            raise ValueError("added parameter count differs from the fixed design")
        provenance = {"experiment": experiment.EXPERIMENT, "seed": seed, "arm": arm,
                      "shared_state_sha256": common_hash, "parameters": parameters, "sources": sources}
        checkpoint = {"config": model.cfg.to_json(), "state_dict": state,
                      "research_cohort": cohort.receipt, "boundary_initialization": provenance}
        experiment.validate_checkpoint(checkpoint, cohort, arm)
        result[arm] = checkpoint
    return result


def confirmation_barrier(cohort, screen_path, sources):
    from scripts.boundary_norm_eval import load_checkpoints, verify_screen_receipt

    _, receipts = load_checkpoints(cohort, [0], sources)
    chains = np.load(experiment.RUNS / "probes/chain_ids_m2.npy", allow_pickle=False)
    return verify_screen_receipt(screen_path, cohort, receipts, sources, chains)


def run(args):
    torch.set_num_threads(2)
    cohort = experiment.load_fixed_cohort(args.cohort_plan)
    sources = experiment.source_receipt()
    if args.seed:
        confirmation_barrier(cohort, args.screen_result, sources)
    elif args.screen_result is not None:
        raise ValueError("seed-zero preparation does not accept a screen result")
    paths = {arm: experiment.role_directory(f"{arm}_s{args.seed}") for arm in experiment.ARMS}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("all three initializer directories must be new")
    checkpoints = make_initializers(source_state(cohort), args.seed, cohort, sources)
    for arm, checkpoint in checkpoints.items():
        directory = paths[arm]
        directory.mkdir(parents=True, exist_ok=False)
        initial = directory / "initial.pt"
        with initial.open("xb") as stream:
            torch.save(checkpoint, stream)
        receipt = {**checkpoint["boundary_initialization"], "initial_sha256": experiment.digest(initial),
                   "cohort_sha256": cohort.receipt["plan_sha256"]}
        with (directory / "initialization.json").open("x") as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps({"seed": args.seed, "initializers": {arm: str(path / "initial.pt")
                                                            for arm, path in paths.items()}}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-plan", required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--screen-result")
    args = parser.parse_args()
    if args.seed and not args.screen_result:
        parser.error("seeds 1 and 2 require a passed --screen-result")
    run(args)


if __name__ == "__main__":
    main()
