"""Check a single-model export row by row against a live float32 torch reference on two full valid sequences.

PYTHONPATH=. python tools/parity32.py submissions/<dir> runs/<name>/last.pt [--tol 1e-4]
The reference runs connectome.model.SeqModel on CPU in float32 (1000-row chunks with carried state) and, when
the export has readout.npz, the same connectome.readout.Head. Prints the maximum absolute error and PASS/FAIL.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from utils import DataPoint

from connectome.model import ModelConfig, SeqModel


@torch.no_grad()
def reference(ckpt, x, head):
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = SeqModel(ModelConfig.from_json(ck["config"]))
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    xt = torch.from_numpy(np.array(x, np.float32))[None]
    state, out = None, []
    for s in range(0, xt.shape[1], 1000):
        p, state = model(xt[:, s:s + 1000], state)
        out.append(p[0].float())
    p = torch.cat(out)
    if head is not None:
        p = head(p, xt[0])
    return p.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", type=Path)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--seqs", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()
    torch.set_num_threads(2)
    sub = args.submission.resolve()
    sys.path.insert(0, str(sub))
    spec = importlib.util.spec_from_file_location("sol", sub / "solution.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    head = None
    if (sub / "readout.npz").exists():
        from connectome.readout import Head
        head = Head.load(sub / "readout.npz")
    X = np.load(ROOT / "data" / "valid" / "X.npy", mmap_mode="r")
    seq_ix = np.load(ROOT / "data" / "valid" / "seq_ix.npy")
    worst = 0.0
    for s in args.seqs:
        x = np.asarray(X[s])
        ref = reference(args.ckpt, x, head)
        m = mod.PredictionModel()
        out = np.zeros_like(ref)
        for t in range(len(x)):
            p = m.predict(DataPoint(int(seq_ix[s]), t, t >= 99, x[t]))
            if p is not None:
                out[t] = p
        err = float(np.abs(out[99:] - ref[99:]).max())
        worst = max(worst, err)
        print(f"sequence {s}: max |export - torch fp32| = {err:.3e}", flush=True)
    print(f"{'PASS' if worst <= args.tol else 'FAIL'} max error {worst:.3e} (tol {args.tol:g}, head={'yes' if head else 'no'})")
    sys.exit(0 if worst <= args.tol else 1)


if __name__ == "__main__":
    main()
