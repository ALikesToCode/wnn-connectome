"""Single-core exploratory weight-storage kernels, not a scoring benchmark."""

import os

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[name] = "1"

import sys
import time

import numba
import numpy as np
from numba import njit


@njit(fastmath=True)
def bf16(w, x, out):
    for j in range(out.size):
        acc = np.float32(0)
        for i in range(x.size):
            value = np.uint32(np.uint32(w[j, i]) << 16).view(np.float32)
            acc += value * x[i]
        out[j] = acc


@njit(fastmath=True)
def int8(w, x, out):
    for j in range(out.size):
        acc = np.float32(0)
        for i in range(x.size):
            acc += np.float32(w[j, i]) * x[i]
        out[j] = acc


@njit(fastmath=True)
def fp32(w, x, out):
    for j in range(out.size):
        acc = np.float32(0)
        for i in range(x.size):
            acc += w[j, i] * x[i]
        out[j] = acc


@njit(fastmath=True)
def blas(w, x, out):
    np.dot(w, x, out)


def compact_columns(bfloat, block):
    @njit(fastmath=True)
    def kernel(w, x, out):
        # w is (output blocks, input, SIMD lanes). Blocks of 32 keep output
        # accumulators in L1; block == output size is ordinary input-major.
        for b in range(w.shape[0]):
            for j in range(block):
                out[b * block + j] = np.float32(0)
            for i in range(x.size):
                for j in range(block):
                    raw = w[b, i, j]
                    if bfloat:
                        value = np.uint32(np.uint32(raw) << 16).view(np.float32)
                    else:
                        value = np.float32(raw)
                    out[b * block + j] += value * x[i]

    return kernel


def flat_kernel(bfloat, shaped):
    @njit(fastmath=True)
    def kernel(w, x, out, start, ni, no):
        view = w[start : start + ni * no].reshape(no, ni)
        for j in range(no):
            acc = np.float32(0)
            for i in range(ni):
                raw = view[j, i] if shaped else w[start + j * ni + i]
                value = (
                    np.uint32(np.uint32(raw) << 16).view(np.float32)
                    if bfloat
                    else np.float32(raw)
                )
                acc += value * x[i]
            out[j] = acc

    return kernel


@njit
def repeat_flat(fn, w, x, out, n):
    for _ in range(n):
        fn(w, x, out, 13, x.size, out.size)


def flat_index():
    rng = np.random.default_rng(3)
    for bfloat in (True, False):
        w = rng.normal(size=13 + 384 * 128).astype(np.float32)
        w = (
            (w.view(np.uint32) >> 16).astype(np.uint16)
            if bfloat
            else (w * 30).astype(np.int8)
        )
        x, out = rng.normal(size=128).astype(np.float32), np.empty(384, np.float32)
        for shaped in (False, True):
            fn = flat_kernel(bfloat, shaped)
            repeat_flat(fn, w, x, out, 1)
            times = []
            for _ in range(2):
                start = time.perf_counter()
                repeat_flat(fn, w, x, out, 10000)
                times.append((time.perf_counter() - start) * 100)
            asm = fn.inspect_asm(fn.signatures[0])
            packed_fma = sum(
                "vfmadd" in line and "ymm" in line for line in asm.splitlines()
            )
            print(
                "flat-index",
                "bf16" if bfloat else "int8",
                "shaped" if shaped else "signed-offset",
                times,
                "packed_fma",
                packed_fma,
                flush=True,
            )


@njit
def repeat(fn, ws, xs, ys, n):
    for _ in range(n):
        for j in range(len(ws)):
            fn(ws[j], xs[j], ys[j])


def main():
    print("numba", numba.__version__, flush=True)
    try:
        fp32(
            np.ones((2, 8), np.float16), np.ones(8, np.float32), np.empty(2, np.float32)
        )
    except (NotImplementedError, numba.core.errors.NumbaError) as exc:
        print("float16:", type(exc).__name__, str(exc)[:150], flush=True)
    rng = np.random.default_rng(13)
    for label, shapes in (
        ("tiny", [(8, 224), (24, 8), (24, 8), (2, 8)]),
        ("gru128", [(128, 224)] + [(384, 128)] * 4 + [(2, 128)]),
        ("lstm128", [(128, 224)] + [(512, 128)] * 4 + [(2, 128)]),
        (
            "ensemble",
            ([(128, 224)] + [(384, 128)] * 4 + [(2, 128)])
            + ([(128, 224)] + [(512, 128)] * 4 + [(2, 128)]),
        ),
        (
            "fused-ensemble",
            [(128, 224)]
            + [(384, 256)] * 2
            + [(2, 128)]
            + [(128, 224)]
            + [(512, 256)] * 2
            + [(2, 128)],
        ),
        ("gru192", [(192, 224)] + [(576, 192)] * 4 + [(2, 192)]),
    ):
        ws = tuple(rng.normal(size=shape).astype(np.float32) for shape in shapes)
        xs = tuple(rng.normal(size=shape[1]).astype(np.float32) for shape in shapes)
        ys = tuple(np.empty(shape[0], np.float32) for shape in shapes)
        for name, fn, matrices in (
            ("blas-C", blas, ws),
            ("blas-F", blas, tuple(np.asfortranarray(w) for w in ws)),
            ("fp32", fp32, ws),
            (
                "bf16",
                bf16,
                tuple((w.view(np.uint32) >> 16).astype(np.uint16) for w in ws),
            ),
            (
                "int8",
                int8,
                tuple(np.clip(w * 30, -127, 127).astype(np.int8) for w in ws),
            ),
        ):
            repeat(fn, matrices, xs, ys, 1)
            times = []
            for _ in range(2):
                start = time.perf_counter()
                repeat(fn, matrices, xs, ys, 10000)
                times.append((time.perf_counter() - start) * 100)
            asm = fn.inspect_asm(fn.signatures[-1])
            print(
                label,
                name,
                "us/set",
                times,
                "ymm",
                asm.count("ymm"),
                "zmm",
                asm.count("zmm"),
                flush=True,
            )
    # A same-working-set comparison with all matrix sizes divisible by 32.
    shapes = [(128, 224)] + [(384, 128)] * 4 + [(512, 128)] * 4
    ws = tuple(rng.normal(size=shape).astype(np.float32) for shape in shapes)
    xs = tuple(rng.normal(size=shape[1]).astype(np.float32) for shape in shapes)
    ys = tuple(np.empty(shape[0], np.float32) for shape in shapes)
    for bfloat in (True, False):
        quantized = tuple(
            (w.view(np.uint32) >> 16).astype(np.uint16)
            if bfloat
            else np.clip(w * 30, -127, 127).astype(np.int8)
            for w in ws
        )
        for block in (8, 16, 32, 64, 128):
            matrices = tuple(
                w.reshape(w.shape[0] // block, block, w.shape[1])
                .transpose(0, 2, 1)
                .copy()
                for w in quantized
            )
            fn = compact_columns(bfloat, block)
            repeat(fn, matrices, xs, ys, 1)
            times = []
            for _ in range(2):
                start = time.perf_counter()
                repeat(fn, matrices, xs, ys, 10000)
                times.append((time.perf_counter() - start) * 100)
            print(
                "blocked-ensemble",
                "bf16" if bfloat else "int8",
                block,
                times,
                flush=True,
            )


if __name__ == "__main__":
    flat_index() if "--flat-index" in sys.argv else main()
