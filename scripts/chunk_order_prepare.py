"""Prepare separate fresh ordinary-GRU checkpoints for the fixed chunk-order arms."""
from __future__ import annotations

import argparse
import json

import torch

from connectome import chunk_order_experiment as experiment


def run(args):
    torch.set_num_threads(2)
    cohort = experiment.load_fixed_cohort(args.cohort_plan)
    sources = experiment.source_receipt()
    if args.seed:
        from scripts.chunk_order_eval import load_checkpoints, verify_screen_receipt

        _, receipts = load_checkpoints(cohort, [0], sources)
        chains, _ = experiment.topology(cohort, cohort.holdout_ids, "screen")
        verify_screen_receipt(args.screen_result, cohort, receipts, sources, chains)
    elif args.screen_result is not None:
        raise ValueError("seed-zero preparation does not accept a screen result")
    paths = {arm: experiment.role_directory(f"{arm}_s{args.seed}") for arm in experiment.ARMS}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("all three chunk-order initializer directories must be new")
    checkpoints = experiment.make_initializers(experiment.source_state(cohort), args.seed, cohort, sources)
    for arm, checkpoint in checkpoints.items():
        directory = paths[arm]
        directory.mkdir(parents=True, exist_ok=False)
        initial = directory / "initial.pt"
        with initial.open("xb") as stream:
            torch.save(checkpoint, stream)
        receipt = {**checkpoint["chunk_order_initialization"], "initial_sha256": experiment.digest(initial),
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
