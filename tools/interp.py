"""Interpolate two checkpoints of the same architecture: w * a + (1 - w) * b (WiSE-FT style).

uv run python tools/interp.py runs/ft/last.pt runs/base/best.pt 0.5 runs/ft/interp50.pt
Buffers (feature stats) are taken from b.
"""
import sys

import torch


def main():
    a, b, w, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    ca = torch.load(a, weights_only=False, map_location="cpu")
    cb = torch.load(b, weights_only=False, map_location="cpu")
    assert ca["config"] == cb["config"], "architectures differ"
    sd = {}
    for k, vb in cb["state_dict"].items():
        va = ca["state_dict"][k]
        sd[k] = vb if k.startswith("feat_") or k == "ema_alphas" else w * va.float() + (1 - w) * vb.float()
    torch.save({"config": cb["config"], "state_dict": sd}, out)


if __name__ == "__main__":
    main()
