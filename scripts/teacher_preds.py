"""Write a weighted ensemble's predictions for every train and valid row, as distillation targets.

uv run python scripts/teacher_preds.py runs/a/best.pt runs/b/best.pt --weights 0.5,0.5 --out T1
Writes data/{train,valid}/<out>.npy (float16, (n_seq, 20000, 2)).
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from connectome.data import ROOT, Prefetcher, Split, T
from connectome.model import ModelConfig, SeqModel


def load(ckpt, dev):
    ck = torch.load(ckpt, weights_only=False, map_location="cpu")
    m = SeqModel(ModelConfig.from_json(ck["config"]))
    m.load_state_dict(ck["state_dict"])
    return m.to(dev).eval()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+", type=Path)
    ap.add_argument("--weights", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    ws = [float(w) for w in a.weights.split(",")] if a.weights else [1.0 / len(a.ckpts)] * len(a.ckpts)
    models = [load(c, dev) for c in a.ckpts]
    for name in ("valid", "train"):
        split = Split(name)
        out = np.lib.format.open_memmap(ROOT / name / f"{a.out}.npy.tmp", "w+", np.float16, (split.n, T, 2))
        batches = [np.arange(i, min(i + a.batch, split.n)) for i in range(0, split.n, a.batch)]
        for b, (x, _, _) in zip(batches, Prefetcher(split, batches)):
            x = x.to(dev, non_blocking=True)
            acc = torch.zeros(len(b), T, 2, device=dev)
            for w, m in zip(ws, models):
                st, outs = None, []
                for s in range(0, T, 1000):
                    o, st = m(x[:, s:s + 1000], st)
                    outs.append(o.float())
                acc += w * torch.cat(outs, 1)
            out[b[0]:b[-1] + 1] = acc.cpu().numpy().astype(np.float16)
        out.flush()
        del out
        (ROOT / name / f"{a.out}.npy.tmp").rename(ROOT / name / f"{a.out}.npy")
        print(name, "written", flush=True)


if __name__ == "__main__":
    main()
