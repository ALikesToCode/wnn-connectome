"""Adversarial validation: can per-sequence summary statistics tell train from valid sequences?"""
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from connectome.data import Split


def summarize(x):
    """x (B, T, 112) -> (B, k) per-sequence statistics using features only (no targets, no mask)."""
    d = np.diff(x, axis=1)
    chg = d != 0
    groups = [slice(0, 22), slice(22, 44), slice(44, 52), slice(52, 74), slice(74, 96), slice(96, 104), slice(104, 112)]
    out = [x.mean(1), x.std(1), np.abs(d).mean(1)]
    for g in groups:
        c = chg[:, :, g].any(-1)
        out.append(c.mean(1, keepdims=True))
        dd = np.abs(d[:, :, g])
        nz = np.where(dd > 0, dd, np.nan)
        out.append(np.nanmedian(nz.reshape(len(x), -1), axis=1, keepdims=True))
    return np.concatenate(out, 1)


def stats(split, idx):
    rows = []
    for i in range(0, len(idx), 64):
        x, _, _ = split.batch(idx[i:i + 64])
        rows.append(summarize(x))
    return np.concatenate(rows)


def main():
    tr, va = Split("train"), Split("valid")
    rng = np.random.default_rng(0)
    ti = np.sort(rng.choice(tr.n, 2500, replace=False))
    F = np.concatenate([stats(tr, ti), stats(va, np.arange(va.n))])
    y = np.r_[np.zeros(len(ti)), np.ones(va.n)]
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(F, y):
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.5, verbose=-1)
        m.fit(F[a], y[a])
        oof[b] = m.predict_proba(F[b])[:, 1]
    print("train-vs-valid AUC", roc_auc_score(y, oof))
    m.fit(F, y)
    top = np.argsort(-m.feature_importances_)[:15]
    print("top features", top.tolist(), m.feature_importances_[top].tolist())
    p_train = oof[: len(ti)]
    np.save("runs/adversarial_train_idx.npy", ti)
    np.save("runs/adversarial_p_train.npy", p_train)
    print("P(valid) on train seqs: quantiles", np.quantile(p_train, [0.5, 0.9, 0.99]).round(3).tolist())


if __name__ == "__main__":
    main()
