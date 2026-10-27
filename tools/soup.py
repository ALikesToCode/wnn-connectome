"""Uniform weight average ("model soup") of checkpoints fine-tuned from the same base.

uv run python tools/soup.py runs/soup.pt runs/ft_a/last.pt runs/ft_b/last.pt ...
Buffers (feature stats) are taken from the first checkpoint; all must share one config.
"""
import sys

import torch


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    cks = [torch.load(p, weights_only=False, map_location="cpu") for p in paths]
    assert all(c["config"] == cks[0]["config"] for c in cks), "architectures differ"
    sd = {}
    for k, v0 in cks[0]["state_dict"].items():
        keep = k.startswith("feat_") or k == "ema_alphas"
        sd[k] = v0 if keep else sum(c["state_dict"][k].float() for c in cks) / len(cks)
    torch.save({"config": cks[0]["config"], "state_dict": sd}, out)


if __name__ == "__main__":
    main()
