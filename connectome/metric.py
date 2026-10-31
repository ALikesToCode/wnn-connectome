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
    for x, y, m in Prefetcher(split, batches, reuse=True):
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


def _wp_from_moments(s: np.ndarray) -> float:
    """weighted_pearson from float64 sums (w, wy, wp, wyy, wpp, wyp) with w = |clip(y)|."""
    W, wy, wp, wyy, wpp, wyp = s
    if W < 1e-8:
        return 0.0
    my, mp = wy / W, wp / W
    sy = np.sqrt(max(wyy / W - my * my, 0.0))
    sp = np.sqrt(max(wpp / W - mp * mp, 0.0))
    if sy <= 1e-8 or sp <= 1e-8:
        return 0.0
    return float(np.clip((wyp / W - my * mp) / (sy * sp), -1, 1))


@torch.no_grad()
def score(preds: np.ndarray, Y: np.ndarray, M: np.ndarray | None, block: int = 128):
    """preds/Y (n, T, 2); M (n, T) is_scored or None. Returns WP on the mask and on all rows.

    Streams blocks of sequences through the GPU and accumulates float64 weighted moments, so a full
    valid split scores in seconds instead of minutes of numpy boolean indexing.
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tags = ["all"] + ([] if M is None else ["mask"])
    sums = {t: torch.zeros(6, 2, dtype=torch.float64, device=dev) for t in tags}
    for i in range(0, len(Y), block):
        y = torch.from_numpy(np.ascontiguousarray(Y[i:i + block, WARMUP:])).to(dev).clamp(-2, 2).double()
        p = torch.from_numpy(np.ascontiguousarray(preds[i:i + block, WARMUP:])).to(dev).float().clamp(-2, 2).double()
        w = y.abs()
        for t in tags:
            ww = w if t == "all" else w * torch.from_numpy(np.ascontiguousarray(M[i:i + block, WARMUP:])).to(dev).unsqueeze(-1)
            wy, wp = ww * y, ww * p
            sums[t] += torch.stack([ww.sum((0, 1)), wy.sum((0, 1)), wp.sum((0, 1)), (wy * y).sum((0, 1)),
                                    (wp * p).sum((0, 1)), (wy * p).sum((0, 1))])
    res = {}
    for t in tags:
        s = sums[t].cpu().numpy()
        if t == "mask" and not M[:, WARMUP:].any():
            continue
        ks = [_wp_from_moments(s[:, k]) for k in range(2)]
        res[f"t0_{t}"], res[f"t1_{t}"] = ks
        res[f"wp_{t}"] = float(np.mean(ks))
    return res


def evaluate(model, split: Split, idx: np.ndarray, device, subsets: dict | None = None, batch: int = 128):
    """subsets: name -> sequence indices; suffix each subset's all-row and masked scores with its name."""
    idx = np.sort(idx)
    preds, Y, M = predict_split(model, split, idx, device, batch=batch)
    res = score(preds, Y, M if M.any() else None)
    for name, sub in (subsets or {}).items():
        sel = np.isin(idx, sub)
        if sel.any():
            r = score(preds[sel], Y[sel], M[sel] if M[sel].any() else None)
            res.update({f"{key}_{name}": value for key, value in r.items()})
            res[f"wp_mask_{name}"] = r.get("wp_mask", float("nan"))
    return res
