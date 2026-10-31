"""RESEARCH_20261031_SCALE_LLM.md Addendum 2: ENS6 + one causal member at fixed weights, on B and unlinked B.

PYTHONPATH=. .venv/bin/python -I runs/tfS_member_20261031/member_blend.py   (run from the repo root)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import numpy as np
import torch

from connectome.data import ROOT, WARMUP, Split
from connectome.metric import predict_split, score
from connectome.train import VALID_B
from scripts.student_anatomy import load

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = torch.device("cuda:0")
valid = Split("valid", "P3")
b = np.sort(VALID_B)
a = np.setdiff1d(np.arange(valid.n), b)
chains = np.load("runs/probes/chain_ids_m2.npy")
vc = chains[-valid.n:]
unlinked = ~np.isin(vc[b], vc[a])
ens = np.asarray(np.load(ROOT / "valid" / "ENS6.npy", mmap_mode="r")[b], np.float32)


def wcorr(p, q, y, m):
    """Weighted (|clip(y)| on scored rows after warm-up) correlation of two predictions, mean over targets."""
    out = []
    for k in range(2):
        mk = m[:, WARMUP:].ravel()
        w = np.abs(np.clip(y[:, WARMUP:, k].ravel()[mk], -2, 2)).astype(np.float64)
        x, z = p[:, WARMUP:, k].ravel()[mk].astype(np.float64), q[:, WARMUP:, k].ravel()[mk].astype(np.float64)
        W = w.sum(); x -= (w * x).sum() / W; z -= (w * z).sum() / W
        out.append((w * x * z).sum() / np.sqrt((w * x * x).sum() * (w * z * z).sum()))
    return round(float(np.mean(out)), 5)


def sc(p, y, m, sel):
    return round(score(p[sel], y[sel], m[sel])["wp_mask"], 6)


rows = []
y = m = None
for name in ("tfS_la16ens_c2", "gru256_la16ens_e6"):
    model = load(name, dev)
    p, y, m = predict_split(model, valid, b, dev, batch=16)
    del model; torch.cuda.empty_cache()
    rec = {"member": name, "member_B": sc(p, y, m, slice(None)), "corr_with_ENS6": wcorr(p, ens, y, m)}
    for w in (1 / 7, 0.25):
        bl = (1 - w) * ens + w * p
        rec[f"w{w:.4f}"] = {"B": sc(bl, y, m, slice(None)), "B_unlinked": sc(bl, y, m, unlinked)}
    rows.append(rec)
base = {"ENS6_B": sc(ens, y, m, slice(None)), "ENS6_B_unlinked": sc(ens, y, m, unlinked),
        "n_B": int(len(b)), "n_unlinked": int(unlinked.sum())}
out = {"base": base, "members": rows}
print(json.dumps(out, indent=1))
Path("runs/tfS_member_20261031/result.json").write_text(json.dumps(out, indent=1))
