"""Compare single-threaded float32 GEMV kernels; run pinned to one core.

For the optional BLAS comparison: uv run --with scipy python tools/bench_kernels.py
"""

import argparse
import os

for _name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_name] = "1"

import time

import numpy as np
from numba import njit


@njit(fastmath=True, cache=True)
def rows(w, x, out):
    for j in range(w.shape[0]):
        acc = np.float32(0)
        for i in range(x.size):
            acc += w[j, i] * x[i]
        out[j] = acc


@njit(fastmath=True, cache=True)
def columns(w, x, out):
    out[:] = 0
    for i in range(x.size):
        for j in range(out.size):
            out[j] += w[i, j] * x[i]


@njit(fastmath=True, cache=True)
def blocks(w, x, out):
    # (output blocks, input, 32) keeps contiguous SIMD lanes independent.
    for b in range(w.shape[0]):
        for j in range(32):
            out[b * 32 + j] = 0
        for i in range(x.size):
            for j in range(32):
                out[b * 32 + j] += w[b, i, j] * x[i]


@njit(cache=True)
def dot(w, x, out):
    np.dot(w, x, out)


@njit(fastmath=True, cache=True)
def registers(w, x, out):
    for b in range(w.shape[0]):
        a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = np.float32(0)
        for i in range(x.size):
            v = x[i]
            a0 += w[b, i, 0] * v
            a1 += w[b, i, 1] * v
            a2 += w[b, i, 2] * v
            a3 += w[b, i, 3] * v
            a4 += w[b, i, 4] * v
            a5 += w[b, i, 5] * v
            a6 += w[b, i, 6] * v
            a7 += w[b, i, 7] * v
        out[b * 8] = a0
        out[b * 8 + 1] = a1
        out[b * 8 + 2] = a2
        out[b * 8 + 3] = a3
        out[b * 8 + 4] = a4
        out[b * 8 + 5] = a5
        out[b * 8 + 6] = a6
        out[b * 8 + 7] = a7


@njit
def repeat(fn, w, x, out, n):
    for _ in range(n):
        fn(w, x, out)


@njit
def repeat_set(fn, matrices, inputs, outputs, n):
    for _ in range(n):
        for j in range(len(matrices)):
            fn(matrices[j], inputs[j], outputs[j])


def working_sets(rng):
    cases = [
        (kind, size, layers, 1)
        for kind in ("gru", "lstm")
        for size, layers in ((128, 2), (192, 2), (256, 2), (256, 3))
    ]
    cases.append(("gru", 192, 2, 3))
    for kind, size, layers, ensemble in cases:
        gates = 3 if kind == "gru" else 4
        shapes = (
            [(size, 448)] + [(gates * size, size)] * (2 * layers) + [(2, size)]
        ) * ensemble
        matrices = tuple(
            rng.standard_normal(shape, dtype=np.float32) for shape in shapes
        )
        inputs = tuple(
            rng.standard_normal(shape[1], dtype=np.float32) for shape in shapes
        )
        outputs = tuple(np.empty(shape[0], dtype=np.float32) for shape in shapes)
        for name, fn, layout in (
            ("rows", rows, matrices),
            ("columns", columns, tuple(w.T.copy() for w in matrices)),
            ("dot_C", dot, matrices),
            ("dot_F", dot, tuple(np.asfortranarray(w) for w in matrices)),
        ):
            repeat_set(fn, layout, inputs, outputs, 1)
            times = []
            for _ in range(3):
                start = time.perf_counter()
                repeat_set(fn, layout, inputs, outputs, 1000)
                times.append((time.perf_counter() - start) * 1000)
            error = max(
                float(np.max(np.abs(w @ x - out)))
                for w, x, out in zip(matrices, inputs, outputs)
            )
            print(
                f"{kind}-{size}-{layers} x{ensemble} {name:8}: {min(times):8.3f} us/matrix-set error={error:.3g}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--working-set", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(43)
    if args.working_set:
        working_sets(rng)
        return
    for ni, no in ((448, 128), (128, 384), (192, 576), (256, 768), (256, 1024)):
        w = rng.standard_normal((no, ni), dtype=np.float32)
        x = rng.standard_normal(ni, dtype=np.float32)
        ref = w @ x
        variants = [
            ("rows", rows, w),
            ("columns", columns, w.T.copy()),
            ("regs8", registers, w.reshape(no // 8, 8, ni).transpose(0, 2, 1).copy()),
            ("blocks32", blocks, w.reshape(no // 32, 32, ni).transpose(0, 2, 1).copy()),
            ("dot", dot, w),
            ("dot_F", dot, np.asfortranarray(w)),
        ]
        for name, fn, layout in variants:
            out = np.empty(no, dtype=np.float32)
            try:
                repeat(fn, layout, x, out, 1)
            except ImportError as exc:
                print(f"{ni}x{no} {name}: unavailable: {exc}", flush=True)
                continue
            times = []
            for _ in range(3):
                start = time.perf_counter()
                repeat(fn, layout, x, out, 5000)
                times.append((time.perf_counter() - start) * 1e6 / 5000)
            print(
                f"{ni}x{no} {name:8} {min(times):7.3f} us  max_error={np.max(np.abs(ref - out)):.3g}",
                flush=True,
            )


if __name__ == "__main__":
    main()
