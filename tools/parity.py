"""Check an exported 2-model submission against cached torch predictions on valid sequences 0 and 1.

uv run python tools/parity.py submissions/<dir> runs/a/best.valid.npy runs/b/best.valid.npy
The caches come from tools/ensemble.py; members are averaged 0.5/0.5 (pass one cache twice for a single).
If the export has a readout head (readout.npz), the reference goes through connectome.readout too.
"""
import importlib.util, sys
from pathlib import Path
import numpy as np
sub = Path(sys.argv[1]).resolve(); caches = sys.argv[2:4]; seqs = [0, 1]
sys.path.insert(0, str(sub))
spec = importlib.util.spec_from_file_location("sol", sub / "solution.py"); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sys.path.insert(0, '/home/mysterious/storage/github/wnn-connectome/tools')
from utils import DataPoint
X = np.load('data/valid/X.npy', mmap_mode='r'); seq_ix = np.load('data/valid/seq_ix.npy')
ref = 0.5 * np.load(caches[0], mmap_mode='r')[seqs].astype(np.float32) + 0.5 * np.load(caches[1], mmap_mode='r')[seqs].astype(np.float32)
if (sub / "readout.npz").exists():
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from connectome.readout import Head
    head = Head.load(sub / "readout.npz")
    ref = np.stack([head(torch.from_numpy(ref[j]), torch.from_numpy(np.array(X[s]))).numpy() for j, s in enumerate(seqs)])
    print("reference includes the readout head")
m = mod.PredictionModel()
worst = 0.0
for j, s in enumerate(seqs):
    x = np.asarray(X[s])
    out = np.zeros((20000, 2), np.float32)
    for t in range(20000):
        p = m.predict(DataPoint(int(seq_ix[s]), t, t >= 99, x[t]))
        if p is not None:
            out[t] = p
    d = np.abs(out[99:] - ref[j, 99:]).max()
    worst = max(worst, d)
    print(f"seq {s}: max |export - torch| = {d:.2e}  (pred std {out[99:].std():.3f})")
print("PASS" if worst < 5e-3 else "FAIL")
