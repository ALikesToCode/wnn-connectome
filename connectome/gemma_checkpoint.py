"""Adapter-only training state for resumable Gemma experiments."""
from __future__ import annotations

import os
from pathlib import Path

import torch


def save(path: Path, model, optimizer, rng, step: int, args: dict) -> None:
    state = {"step": step, "args": args, "optimizer": optimizer.state_dict(),
             "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all(),
             "trainable": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
             "feat_mean": model.feats.feat_mean.cpu(), "feat_std": model.feats.feat_std.cpu()}
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def restore(path: Path, model, optimizer, rng, args: dict) -> int:
    state = torch.load(path, weights_only=False, map_location="cpu")
    if state["args"] != args:
        raise ValueError("Gemma resume arguments differ from the saved recipe")
    with torch.no_grad():
        parameters = dict(model.named_parameters())
        for name, tensor in state["trainable"].items():
            parameters[name].copy_(tensor)
        model.feats.feat_mean.copy_(state["feat_mean"])
        model.feats.feat_std.copy_(state["feat_std"])
    optimizer.load_state_dict(state["optimizer"])
    rng.bit_generator.state = state["rng"]
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["step"]
