"""Score causal residual networks on top of their causal base (RESEARCH_20261030_RESIDUAL.md, pre-registered).

Each arm's run R was trained on clip(T) - clip(C). Against C alone it reports: valid B (true mask) of C + R at
the fixed beta = 1 with a paired chain bootstrap; C + beta R with beta chosen on valid A; the 400 model-unseen
train holdout (|y| x P3) at beta = 1; and the metric-weighted correlation of R with the true residual T - C and
with the label residual y - C on B, over all scored rows, quiet rows, tick class 3 and quiet class-3 rows.
PYTHONPATH=. python -m scripts.residual_probe --causal ENS6 --arm res_la16_e6:LA16 --arm res_la64_e6:LA64 --out PATH
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from connectome.data import ROOT, WARMUP, Split, holdout_split
from connectome.metric import predict_split
from connectome.train import RUNS, VALID_B
from scripts.error_anatomy import row_features
from scripts.holdout_eval import soft_wp
from scripts.layer_probe import bootstrap, six_moments, wp
from scripts.pair_eval import weighted_corr
from scripts.student_anatomy import load

BETAS = tuple(float(b) for b in np.round(np.arange(0, 1.501, 0.125), 3))
CLASS3_TICK = 0.656868  # the coarsest tick class (NOTES.md, tick classes)


def combine(causal, resid, beta):
    return np.clip(causal + beta * resid, -2, 2).astype(np.float32)


def best_beta(scores):
    """Highest-scoring beta; ties go to the smaller correction."""
    return min(scores, key=lambda b: (-scores[b], b))


def gate(gain_b, ci_b, gain_holdout):
    return bool(gain_b >= 0.0010 and ci_b[0] > 0 and gain_holdout >= 0.0005)


def cached(split, name, idx):
    a = np.load(ROOT / split / f"{name}.npy", mmap_mode="r")
    return np.clip(np.asarray(a[idx], np.float32), -2, 2)


def moments(pred, y, m):
    return six_moments(torch.from_numpy(y), torch.from_numpy(pred), torch.from_numpy(m.astype(np.float64))).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--causal", default="ENS6")
    ap.add_argument("--arm", action="append", required=True, help="RUN:TEACHER")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("choose a new output path; existing results are never overwritten")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    valid, train = Split("valid", "P3"), Split("train", "P3")
    idx_b = np.sort(VALID_B)
    idx_a = np.setdiff1d(np.arange(valid.n), idx_b)
    _, hold = holdout_split(train.n, 400, seed=0)
    hold = np.sort(hold)
    groups = np.load(RUNS / "probes/chain_ids_m2.npy")[-valid.n:][idx_b]
    class3 = np.isclose(np.load(RUNS / "probes/valid_tick.npy")[idx_b], CLASS3_TICK, atol=1e-3)[:, None]
    quiet = row_features(idx_b)[1] == 0
    c_a, c_b = cached("valid", args.causal, idx_a)[:, WARMUP:], cached("valid", args.causal, idx_b)[:, WARMUP:]
    c_h = cached("train", args.causal, hold)
    p3_h = np.asarray(train.Pa.mm[hold], np.float32)
    report = {"causal": args.causal, "betas": BETAS, "arms": {}}
    for arm in args.arm:
        run, teacher = arm.split(":")
        model = load(run, dev)
        r_a, y_a, m_a = (a[:, WARMUP:] for a in predict_split(model, valid, idx_a, dev))
        r_b, y_b, m_b = (a[:, WARMUP:] for a in predict_split(model, valid, idx_b, dev))
        r_h, y_h, _ = predict_split(model, train, hold, dev)
        base = moments(c_b, y_b, m_b)
        on_a = {b: wp(moments(combine(c_a, r_a, b), y_a, m_a)) for b in BETAS}
        beta_a = best_beta(on_a)
        out = {"teacher": teacher, "causal_B": wp(base), "A_by_beta": on_a, "beta_A": beta_a}
        for label, beta in (("beta1", 1.0), ("betaA", beta_a)):
            new = moments(combine(c_b, r_b, beta), y_b, m_b)
            out[label] = {"B": wp(new), "gain_B": wp(new) - wp(base), "ci95_chain": bootstrap(base, new, groups)}
        hold_base, hold_new = soft_wp(c_h, y_h, p3_h), soft_wp(combine(c_h, r_h, 1.0), y_h, p3_h)
        out["holdout"] = {"causal": hold_base, "beta1": hold_new, "gain": round(hold_new - hold_base, 5)}
        true_r = cached("valid", teacher, idx_b)[:, WARMUP:] - c_b
        label_r = np.clip(y_b, -2, 2) - c_b
        subsets = {"all": m_b, "quiet": m_b & quiet, "class3": m_b & class3, "quiet_class3": m_b & quiet & class3}
        out["corr_with_teacher_residual"] = {k: weighted_corr(r_b, true_r, y_b, s) for k, s in subsets.items()}
        out["corr_with_label_residual"] = {k: weighted_corr(r_b, label_r, y_b, s) for k, s in subsets.items()}
        out["gate_pass"] = gate(out["beta1"]["gain_B"], out["beta1"]["ci95_chain"], out["holdout"]["gain"])
        report["arms"][run] = out
        print(json.dumps({run: out}, indent=1), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
