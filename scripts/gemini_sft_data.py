"""Gemini supervised-tuning data and matched evaluation rows (RESEARCH_20261031_SCALE_LLM.md).

Each example is one causal row t of one sequence, written as text: the last four rows (r-3..r0) and the
means of the last 16, 64, 256 and 1,024 rows, all 112 features as z-scores x10 rounded to integers in
[-99, 99]. The answer is both targets x100 as integers, clipped to +-500. Train rows are sampled from the
non-holdout train sequences with probability P3 (the scored-row model); evaluation rows are uniform over the
true scored rows of valid half B. The same inputs are also saved as floats, so a local model can be fitted on
exactly the examples Gemini sees.

    .venv/bin/python scripts/gemini_sft_data.py --out runs/gemini_sft_20261031 --train 30000 --eval 5000
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from connectome.data import ROOT, WARMUP, holdout_split

T = 20_000
N_TRAIN_SEQ, N_VALID_SEQ = 10_607, 1_873
VALID_B = np.sort(np.random.default_rng(123).permutation(N_VALID_SEQ)[N_VALID_SEQ // 2:])  # as connectome.train
LAGS = (3, 2, 1, 0)
WINDOWS = (16, 64, 256, 1024)
SYSTEM = ("Each line lists 112 anonymised market features as z-scores times 10. r0 is the current row and r-k "
          "the row k steps earlier; mK is the mean of the last K rows up to r0. Reply with the two targets "
          "for r0 as integers (target times 100), separated by one space.")


def feature_stats(X: np.ndarray, rng: np.random.Generator, n_seq: int = 200, stride: int = 100):
    rows = np.concatenate([X[s, ::stride] for s in np.sort(rng.choice(X.shape[0], n_seq, replace=False))])
    return rows.mean(0), np.maximum(rows.std(0), 1e-6)


def context(X: np.ndarray, s: int, t: int, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """(8, 112) float32: rows t-3..t, then the means of the last 16/64/256/1024 rows, standardised."""
    lo = max(0, t - max(WINDOWS) + 1)
    z = (np.asarray(X[s, lo:t + 1], np.float64) - mu) / sd
    out = [z[len(z) - 1 - k] if len(z) > k else z[0] for k in LAGS]
    out += [z[-w:].mean(0) for w in WINDOWS]
    return np.stack(out).astype(np.float32)


def as_text(c: np.ndarray) -> str:
    names = [f"r-{k}" if k else "r0" for k in LAGS] + [f"m{w}" for w in WINDOWS]
    q = np.clip(np.rint(c * 10), -99, 99).astype(int)
    return "\n".join(f"{n}: " + " ".join(map(str, row)) for n, row in zip(names, q))


def answer(y: np.ndarray) -> str:
    a, b = np.clip(np.rint(np.asarray(y, np.float64) * 100), -500, 500).astype(int)
    return f"{a} {b}"


def example(c: np.ndarray, y: np.ndarray | None) -> dict:
    turns = [{"role": "user", "parts": [{"text": as_text(c)}]}]
    if y is not None:
        turns.append({"role": "model", "parts": [{"text": answer(y)}]})
    return {"systemInstruction": {"role": "system", "parts": [{"text": SYSTEM}]}, "contents": turns}


def sample_train_rows(P: np.ndarray, seqs: np.ndarray, n: int, rng: np.random.Generator):
    """n (seq, t) pairs: sequences uniform, rows t >= WARMUP with probability proportional to P3."""
    out = []
    per = np.bincount(rng.integers(0, len(seqs), n), minlength=len(seqs))
    for s, k in zip(seqs, per):
        if k:
            p = np.asarray(P[s, WARMUP:], np.float64)
            out += [(int(s), int(t) + WARMUP) for t in rng.choice(len(p), k, replace=False, p=p / p.sum())]
    return out


def sample_scored_rows(M: np.ndarray, seqs: np.ndarray, n: int, rng: np.random.Generator):
    """n (seq, t) pairs uniform over the true scored rows (t >= WARMUP) of the given sequences."""
    rows = [(int(s), int(t)) for s in seqs for t in np.flatnonzero(M[s]) if t >= WARMUP]
    return [rows[i] for i in np.sort(rng.choice(len(rows), n, replace=False))]


def drop_cache(X: np.ndarray):
    """Release X's page cache: the 90 GB train file streamed through the cache pushes the machine into swap."""
    fd = os.open(X.filename, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def write(path: Path, X, Y, rows, mu, sd, extra: dict | None = None, with_answer: bool = True):
    ctx = np.empty((len(rows), len(LAGS) + len(WINDOWS), X.shape[-1]), np.float32)
    for i, (s, t) in enumerate(rows):
        ctx[i] = context(X, s, t, mu, sd)
        if i % 2000 == 1999:
            drop_cache(X)
    drop_cache(X)
    ys = np.stack([Y[s, t] for s, t in rows]).astype(np.float32)
    with open(path.with_suffix(".jsonl"), "w") as f:
        f.writelines(json.dumps(example(c, y if with_answer else None)) + "\n" for c, y in zip(ctx, ys))
    np.savez_compressed(path.with_suffix(".npz"), ctx=ctx, y=ys, rows=np.array(rows, np.int64), **(extra or {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=30_000)
    ap.add_argument("--val", type=int, default=500, help="tuning-time validation rows from the 400 train holdout")
    ap.add_argument("--eval", type=int, default=5_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    tr = {k: np.load(ROOT / "train" / f"{k}.npy", mmap_mode="r") for k in ("X", "Y", "P3")}
    va = {k: np.load(ROOT / "valid" / f"{k}.npy", mmap_mode="r") for k in ("X", "Y", "M", "ENS6")}
    fit, hold = holdout_split(N_TRAIN_SEQ, 400, seed=0)
    mu, sd = feature_stats(tr["X"], rng)
    np.savez(out / "feature_stats.npz", mu=mu, sd=sd)

    train_rows = sample_train_rows(tr["P3"], fit, args.train, rng)
    val_rows = sample_train_rows(tr["P3"], hold, args.val, rng)
    eval_rows = sample_scored_rows(va["M"], VALID_B, args.eval, rng)
    write(out / "train", tr["X"], tr["Y"], train_rows, mu, sd)
    write(out / "val", tr["X"], tr["Y"], val_rows, mu, sd)
    ens6 = np.stack([va["ENS6"][s, t] for s, t in eval_rows]).astype(np.float32)
    write(out / "eval", va["X"], va["Y"], eval_rows, mu, sd, extra={"ens6": ens6}, with_answer=False)
    print(json.dumps({"train": len(train_rows), "val": len(val_rows), "eval": len(eval_rows),
                      "fit_seqs": len(fit), "eval_seqs": len(VALID_B)}))


if __name__ == "__main__":
    main()
