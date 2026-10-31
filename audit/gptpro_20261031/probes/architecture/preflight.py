"""Authenticate corresponding train-only seed0/1/2 backbones before GPU spending."""
import argparse
import json
from pathlib import Path

import torch

from architecture.model import load_initializer
from architecture.provenance import verify_history


def check(paths):
    if set(paths) != {0, 1, 2}:
        raise ValueError("explicit seed0, seed1 and seed2 base paths are required")
    rows, config, recipe = [], None, None
    for seed, path in sorted(paths.items()):
        path = Path(path)
        if not path.is_file() or not path.with_name("meta.json").is_file():
            raise FileNotFoundError(f"base and original meta.json both required: {path}")
        model, ckpt = load_initializer(path, "base")
        if ckpt.get("architecture_format"):
            raise ValueError("preflight requires the original ordinary train-only backbones")
        history = verify_history(path, ckpt)
        meta = json.loads(path.with_name("meta.json").read_text())
        args = meta["args"]
        required = {"seed": seed, "epochs": 6, "batch": 128, "chunk": 1000,
                    "distill": "ENS6", "distill_alpha": 1.}
        if any(args.get(k) != v for k, v in required.items()):
            raise ValueError(f"seed{seed} base metadata does not match the recorded production backbone: {required}")
        recipe_fields = ("lr", "wd", "optimizer", "warmup_frac", "clip", "loss", "holdout", "row_weight",
                         "row_floor", "p_name", "distill_weight", "amp", "max_train", "bag_frac", "bag_seed",
                         "folds", "fold", "train_on_valid", "no_train_data", "init", "cohort_plan")
        mandatory = ("lr", "wd", "warmup_frac", "clip", "loss", "holdout", "row_weight", "row_floor", "p_name", "amp")
        if any(k not in args for k in mandatory):
            raise ValueError("original backbone optimizer/weight/holdout metadata is incomplete")
        current_recipe = {k: args.get(k) for k in recipe_fields}
        current_recipe.update(n_train=meta.get("n_train"), optimizer_steps=meta.get("optimizer_steps"))
        if current_recipe["n_train"] is None or current_recipe["optimizer_steps"] is None:
            raise ValueError("original backbone fitting-size/update-count metadata is incomplete")
        if recipe is not None and recipe != current_recipe:
            raise ValueError("original backbone recipes differ beyond seed; refuse a pure seed-variation claim")
        recipe = current_recipe
        current = json.loads(model.cfg.to_json())
        if config is not None and current != config:
            raise ValueError("seed backbones have different ModelConfig semantics")
        config = current
        rows.append({"seed": seed, "history": history, "arguments": args})
    unknown = [k for k, v in recipe.items() if v is None]
    return {"status": "recorded base fitting/config/seed/schedule receipts matched; upstream teacher/P3 selection not certified",
            "unrecorded_recipe_fields": unknown,
            "scope": "within-seed arm matching is required; absent historical flags cannot certify pure seed-only variation",
            "configuration": config, "common_backbone_recipe": recipe, "bases": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", action="append", required=True, help="SEED=CHECKPOINT")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    paths = {}
    for entry in a.base:
        seed, sep, path = entry.partition("=")
        if not sep or not seed.isdigit() or int(seed) in paths:
            p.error("unique SEED=CHECKPOINT entries required")
        paths[int(seed)] = Path(path)
    result = check(paths)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"status": result["status"], "seeds": sorted(paths)}))


if __name__ == "__main__":
    main()
