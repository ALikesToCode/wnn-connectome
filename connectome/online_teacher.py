"""Frozen privileged TCN teacher run on every training batch (training only; never exported or submitted).

The teacher sees exactly the batch the student trains on, after input augmentation, so augmented inputs
get consistent targets instead of stale cached ones (Beyer et al. 2022, RESEARCH.md). It runs like
scripts/tcn_teacher.py predict(): eval mode, no gradients, bf16 autocast. predict() stores float16, which
holds these bf16 outputs exactly, so online outputs match the cached files up to GPU kernel differences.
"""
from __future__ import annotations

import torch


def load_teacher(path, device):
    """Rebuild a scripts/tcn_teacher.py checkpoint with every parameter frozen."""
    from scripts.tcn_teacher import TCN  # lazy: that script imports connectome.train

    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    # building the network draws initial weights; keep the caller's seeded RNG stream untouched
    with torch.random.fork_rng(devices=[]):
        teacher = TCN(cfg["channels"], cfg["kernel"], tuple(cfg["dilations"]), center=cfg["center"],
                      lookahead=cfg["lookahead"])
    teacher.load_state_dict(ck["state_dict"], strict=True)
    return teacher.to(device).eval().requires_grad_(False)


@torch.no_grad()
def teacher_outputs(teacher, x, chunk=16, project=None):
    """x (B, T, 112) -> outputs (B, T, 2) float32 and, with project, project(z) for the activation z
    (b, T, channels) fed to head2. chunk sequences run at a time, and only projections of z are kept."""
    outs, feats = [], []
    for a in range(0, len(x), chunk):
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            out, z = teacher(x[a:a + chunk], features=True)
        outs.append(out.float())
        if project is not None:
            feats.append(project(z))
    return torch.cat(outs), (torch.cat(feats) if project is not None else None)
