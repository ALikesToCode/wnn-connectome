"""How often do the audit's clip discrepancies (F-21 residual, L-01 ENS6) bite? Weighted by |clip(y)|*(P3+.05)."""
import sys, numpy as np
root = sys.argv[1]
for split in ("train", "valid"):
    Y = np.load(f"{root}/{split}/Y.npy", mmap_mode="r"); P = np.load(f"{root}/{split}/P3.npy", mmap_mode="r")
    E = np.load(f"{root}/{split}/ENS6.npy", mmap_mode="r"); L = np.load(f"{root}/{split}/LA16.npy", mmap_mode="r")
    n = Y.shape[0]; idx = np.arange(0, n, max(1, n // 600))  # ~600 sequences sample
    tot = e2 = r2 = sq_res = sq_res_all = 0.0
    for i in idx:
        y = np.clip(Y[i, 99:].astype(np.float32), -2, 2); w = np.abs(y) * (P[i, 99:, None].astype(np.float32) + .05)
        e = E[i, 99:].astype(np.float32); la = L[i, 99:].astype(np.float32)
        tot += w.sum(); e2 += (w * (np.abs(e) > 2)).sum()
        res = np.clip(la, -2, 2) - np.clip(e, -2, 2)
        r2 += (w * (np.abs(res) > 2)).sum()
        sq_res += (w * (np.abs(res) - 2).clip(0) ** 2).sum(); sq_res_all += (w * res ** 2).sum()
    print(f"{split}: sampled {len(idx)} seqs | weight share |ENS6|>2: {e2/tot:.2e} | |clip(LA16)-clip(ENS6)|>2: {r2/tot:.2e} | "
          f"residual clipping squared error / residual energy: {sq_res/max(sq_res_all,1e-30):.2e}")
