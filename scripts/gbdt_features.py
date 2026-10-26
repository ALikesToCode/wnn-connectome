"""Sequence-local causal features for the G1 teacher; column IDs imply no depth order."""
from __future__ import annotations

import numpy as np
from numba import njit

HALF_LIVES = (5, 50, 500)
WINDOWS = (32, 128, 512, 2048)
GROUPS = (
    ("i0_bid_price", 0, 11), ("i0_ask_price", 11, 22),
    ("i0_bid_volume", 22, 33), ("i0_ask_volume", 33, 44),
    ("i0_trade_price", 44, 48), ("i0_trade_volume", 48, 52),
    ("i1_bid_price", 52, 63), ("i1_ask_price", 63, 74),
    ("i1_bid_volume", 74, 85), ("i1_ask_volume", 85, 96),
    ("i1_trade_price", 96, 100), ("i1_trade_volume", 100, 104),
)
EVENT_GROUPS = (("i0_price", 0, 22), ("i0_trade_volume", 48, 52),
                ("i1_price", 52, 74), ("i1_trade_volume", 100, 104))


def feature_names() -> list[str]:
    names = [f"raw_{i}" for i in range(112)] + [f"diff_{i}" for i in range(112)]
    summaries = [g[0] for g in GROUPS] + [f"a{i}" for i in range(8)]
    for half_life in HALF_LIVES:
        for kind in ("ema", "ema_abs_diff"):
            names.extend(f"{kind}_{half_life}_{s}" for s in summaries)
    for name, _, _ in EVENT_GROUPS:
        names.append(f"log_age_{name}")
        names.extend(f"count_{window}_{name}" for window in WINDOWS)
    return names + ["log_step"]


@njit(cache=True)
def _features(x, bounds, event_bounds, half_lives, windows):
    n = len(x)
    out = np.empty((n, 365), np.float32)
    summary = np.empty((n, 20), np.float32)
    events = np.zeros((n, 4), np.int32)
    anchors = np.empty(n, np.int32)
    last_anchor = 0
    for t in range(n):
        for c in range(112):
            out[t, c] = x[t, c]
            out[t, 112 + c] = x[t, c] - x[t - 1, c] if t else 0.0
        for g in range(12):
            start, stop = bounds[g]
            total = 0.0
            for c in range(start, stop):
                total += x[t, c]
            summary[t, g] = total / (stop - start)
        for c in range(8):
            summary[t, 12 + c] = x[t, 104 + c]
        if t:
            for g in range(4):
                start, stop = event_bounds[g]
                for c in range(start, stop):
                    if x[t, c] != x[t - 1, c]:
                        events[t, g] = 1
                        break
        if events[t, 0]:
            last_anchor = t
        anchors[t] = last_anchor

    offset = 224
    for h in half_lives:
        alpha = 1.0 - 2.0 ** (-1.0 / h)
        for kind in range(2):
            for c in range(20):
                state = float(summary[0, c]) if kind == 0 else 0.0
                for t in range(n):
                    value = float(summary[t, c])
                    if kind:
                        value = abs(float(summary[t, c]) - summary[t - 1, c]) if t else 0.0
                    state += alpha * (value - state)
                    out[t, offset + c] = state
            offset += 20
    for g in range(4):
        last = 0
        counts = np.zeros(len(windows), np.int32)
        for t in range(n):
            if events[t, g]:
                last = t
            out[t, offset] = np.log1p(t - last)
            for j in range(len(windows)):
                window = windows[j]
                counts[j] += events[t, g]
                if t >= window:
                    counts[j] -= events[t - window, g]
                out[t, offset + 1 + j] = counts[j]
        offset += 1 + len(windows)
    for t in range(n):
        out[t, offset] = np.log1p(t)
    return out, anchors


def causal_features(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return all-row features and latest i0-price event indices, including warm-up."""
    x = np.asarray(x, dtype=np.float32, order="C")
    if x.ndim != 2 or x.shape[1] != 112 or not len(x):
        raise ValueError("expected a nonempty (steps, 112) sequence")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite input features")
    return _features(x, np.array([(a, b) for _, a, b in GROUPS]),
                     np.array([(a, b) for _, a, b in EVENT_GROUPS]),
                     np.array(HALF_LIVES), np.array(WINDOWS))


def sequence_folds(n: int, k: int, seed: int) -> np.ndarray:
    """Balanced, deterministic folds; no row from a sequence crosses folds."""
    if not 2 <= k <= 4 or n < k:
        raise ValueError("need 2..4 folds and at least one sequence per fold")
    fold = np.empty(n, np.int8)
    fold[np.random.default_rng(seed).permutation(n)] = np.arange(n) % k
    return fold


def sample_rows(n: int, count: int, seed: int, sequence: int) -> np.ndarray:
    """Uniform sampling; scored-row preference enters exactly once through P3 weights."""
    if n <= 99 or not 1 <= count <= n - 99:
        raise ValueError("invalid sample count or sequence length")
    rng = np.random.default_rng(np.random.SeedSequence([seed, sequence, 17]))
    return np.sort(rng.choice(np.arange(99, n), count, replace=False))


def target_weights(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    if not np.isfinite(y).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("invalid labels or mask probabilities")
    return np.abs(np.clip(y, -2, 2)) * (p[:, None].astype(np.float32) + 0.05)
