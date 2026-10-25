"""Global weighted Pearson (the competition metric) and full-split evaluation on GPU."""
from __future__ import annotations

import numpy as np
import torch

from connectome.data import WARMUP, Prefetcher, Split, T


def weighted_pearson(y: np.ndarray, p: np.ndarray) -> float:
    """Same conventions as the organizers' utils.weighted_pearson (clip to +-2, w = |y|)."""
    y = np.clip(np.asarray(y, np.float32), -2, 2).astype(np.float64)
    p = np.clip(np.asarray(p, np.float32), -2, 2).astype(np.float64)
    w = np.abs(y)
    W = w.sum()
    if W < 1e-8:
        return 0.0
    yc = y - (w * y).sum() / W
    pc = p - (w * p).sum() / W
    sy = np.sqrt((w * yc * yc).sum() / W)
    sp = np.sqrt((w * pc * pc).sum() / W)
    if sy <= 1e-8 or sp <= 1e-8:
        return 0.0
    return float(np.clip((w * yc * pc).sum() / W / (sy * sp), -1, 1))


@torch.no_grad()
def predict_split(model, split: Split, idx: np.ndarray, device, batch: int = 128, chunk: int = 1000):
    model.eval()
    preds = np.empty((len(idx), T, 2), np.float32)
    Y = np.empty((len(idx), T, 2), np.float32)
    M = np.empty((len(idx), T), bool)
    batches = [np.sort(idx)[i:i + batch] for i in range(0, len(idx), batch)]
    pos = 0
    for x, y, m in Prefetcher(split, batches):
        Y[pos:pos + len(x)] = y.numpy()
        M[pos:pos + len(x)] = m.numpy()
        x = x.to(device, non_blocking=True)
        state = None
        outs = []
        for s in range(0, T, chunk):
            y, state = model(x[:, s:s + chunk], state)
            outs.append(y.float())
        preds[pos:pos + len(x)] = torch.cat(outs, 1).cpu().numpy()
        pos += len(x)
    model.train()
    return preds, Y, M


def score(preds: np.ndarray, Y: np.ndarray, M: np.ndarray | None):
    """preds/Y (n, T, 2); M (n, T) is_scored or None. Returns WP on the mask and on all rows."""
    need = np.zeros(T, bool)
    need[WARMUP:] = True
    res = {}
    all_rows = np.broadcast_to(need, Y.shape[:2])
    for tag, mask in [("all", all_rows), ("mask", None if M is None else (M & need))]:
        if mask is None or not mask.any():
            continue
        ks = [weighted_pearson(Y[..., k][mask], preds[..., k][mask]) for k in range(2)]
        res[f"t0_{tag}"], res[f"t1_{tag}"] = ks
        res[f"wp_{tag}"] = float(np.mean(ks))
    return res


def evaluate(model, split: Split, idx: np.ndarray, device, subsets: dict | None = None):
    """subsets: name -> array of sequence indices (within split); adds wp_mask_<name>."""
    idx = np.sort(idx)
    preds, Y, M = predict_split(model, split, idx, device)
    res = score(preds, Y, M if M.any() else None)
    for name, sub in (subsets or {}).items():
        sel = np.isin(idx, sub)
        if sel.any():
            r = score(preds[sel], Y[sel], M[sel] if M[sel].any() else None)
            res[f"wp_mask_{name}"] = r.get("wp_mask", float("nan"))
    return res
