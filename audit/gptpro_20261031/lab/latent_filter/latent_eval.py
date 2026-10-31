"""Replay a frozen GRU128 + trained latent-filter adapter on valid (A/B/unlinked) and the 400 train holdout.
Usage: latent_eval.py REPO LAB_DIR ADAPTER_PT|none OUT_JSON  (none = the unchanged backbone)."""
import json, sys
from pathlib import Path
import numpy as np, torch
repo, lab, adapter_pt, out = map(Path, sys.argv[1:5])
sys.path[:0] = [str(lab), str(repo), str(repo / "audit/gptpro_20261031/probes")]
from integration import FrozenBackboneAdapter
from connectome.model import ModelConfig, SeqModel
from connectome.data import Split, WARMUP, holdout_split
from audit_probes.evidence_core import moments, score_moments
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
dev = "cuda:0"
ck = torch.load(repo / "runs/gru128_ens6_e6/last.pt", map_location="cpu", weights_only=True)
bb = SeqModel(ModelConfig.from_json(ck["config"])); bb.load_state_dict(ck["state_dict"], strict=True)
clock = "price"
if str(adapter_pt) != "none":
    ad = torch.load(adapter_pt, map_location="cpu", weights_only=True); clock = ad["clock"]
model = FrozenBackboneAdapter(bb.to(dev), clock)
if str(adapter_pt) != "none":
    model.adapter.load_state_dict(ad["state_dict"], strict=True)
model.eval()

@torch.no_grad()
def replay(split, ids, batch=32):
    acc = {k: [] for k in ("all", "mask", "p3")}
    for a in range(0, len(ids), batch):
        xb, yb, mb, pb = split.batch(ids[a:a + batch], with_p=True)
        x = torch.from_numpy(xb).to(dev); outs, st = [], None
        for s in range(0, x.shape[1], 1000):
            o, st, _ = model(x[:, s:s + 1000], st); outs.append(o.float().cpu().numpy())
        pr = np.concatenate(outs, 1)
        assert np.isfinite(pr).all()
        for i in range(len(xb)):
            y, p, m, rw = yb[i, WARMUP:], pr[i, WARMUP:], mb[i, WARMUP:], pb[i, WARMUP:].astype(np.float64)
            acc["all"].append(moments(y, p, np.ones(len(y)))); acc["mask"].append(moments(y, p, m.astype(np.float64)))
            acc["p3"].append(moments(y, p, rw))
    return {k: np.stack(v) for k, v in acc.items()}

def summ(r, sel):
    return {k: [float(c) for c in score_moments(r[k][sel].sum(0))] for k in r}

valid, train = Split("valid", p_name="P3"), Split("train", p_name="P3")
perm = np.random.default_rng(123).permutation(valid.n); A, B = np.sort(perm[:valid.n // 2]), np.sort(perm[valid.n // 2:])
_, ho = holdout_split(train.n, 400, seed=0)
vr = replay(valid, np.arange(valid.n)); hr = replay(train, np.sort(ho))
chains = np.load(repo / "runs/probes/chain_ids_m2.npy"); vc = chains[train.n:]
unl = B[~np.isin(vc[B], vc[A])]
res = {"adapter": str(adapter_pt), "clock": clock, "A": summ(vr, A), "B": summ(vr, B), "B_unlinked": summ(vr, unl),
       "train_holdout": summ(hr, np.arange(len(ho))),
       "gate": (0.25 * torch.tanh(model.adapter.gate)).tolist()}
np.savez_compressed(str(out).replace(".json", "_moments.npz"), **{f"valid_{k}": v for k, v in vr.items()}, **{f"hold_{k}": v for k, v in hr.items()})
out.write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps({k: (v if k in ("adapter", "clock", "gate") else {kk: round(float(np.mean(vv)), 5) for kk, vv in v.items()}) for k, v in res.items()}))
