"""Weight interpolation and extrapolation along a fine-tune: theta(lam) = base + lam * (ft - base).

lam 1 is the fine-tuned model and 0 its base; 0 < lam < 1 is WiSE-FT style interpolation, lam > 1 moves further
along the valid-adaptation direction. Scores valid B (true mask) and the 400-sequence train holdout (|y| x P3
weights) at each lam. Diagnostic only: A and B are halves of one period, so B cannot show whether extrapolation
would help a later period; it shows what extrapolation costs within the period.
PYTHONPATH=. python -m scripts.ft_interp_probe --base RUN --ft RUN [RUN ...] --out PATH
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from connectome.data import Split, holdout_split
from connectome.metric import predict_split, score
from connectome.model import ModelConfig, SeqModel
from connectome.train import RUNS, VALID_B
from scripts.holdout_eval import soft_wp

LAMBDAS = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


def interpolate(base, ft, lam):
    """base + lam * (ft - base) for floating tensors; any other entry must be identical and is copied."""
    if base.keys() != ft.keys():
        raise ValueError("checkpoints have different parameters")
    out = {}
    for k, b in base.items():
        f = ft[k]
        if b.shape != f.shape:
            raise ValueError(f"shape mismatch for {k}")
        if b.is_floating_point():
            out[k] = b + lam * (f - b)
        elif torch.equal(b, f):
            out[k] = b.clone()
        else:
            raise ValueError(f"non-floating entry {k} differs between checkpoints")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True)
    ap.add_argument("--ft", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("choose a new output path; existing results are never overwritten")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("CONNECTOME_MEM_FRAC", "0.3")))
    base = torch.load(RUNS / args.base / "last.pt", weights_only=False, map_location="cpu")
    cfg = ModelConfig.from_json(base["config"])
    train, valid = Split("train", "P3"), Split("valid", "P3")
    _, hold = holdout_split(train.n, 400, seed=0)
    hold = np.sort(hold)
    p3 = np.asarray(train.Pa.mm[hold], np.float32)
    report = {"base": args.base, "lambdas": list(LAMBDAS), "runs": {}}
    for name in args.ft:
        ft = torch.load(RUNS / name / "last.pt", weights_only=False, map_location="cpu")["state_dict"]
        rows = []
        for lam in LAMBDAS:
            model = SeqModel(cfg)
            model.load_state_dict(interpolate(base["state_dict"], ft, lam))
            model = model.to(dev).eval()
            pb, yb, mb = predict_split(model, valid, np.sort(VALID_B), dev)
            ph, yh, _ = predict_split(model, train, hold, dev)
            rows.append({"lam": lam, "B": score(pb, yb, mb)["wp_mask"], "train_holdout_p3": soft_wp(ph, yh, p3)})
            print(json.dumps({"run": name, **rows[-1]}), flush=True)
        report["runs"][name] = rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
