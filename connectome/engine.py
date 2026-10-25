"""Submission runtime: float32 streaming inference with one compiled entry point.

Weights use the export-selected contiguous GEMV layout. Hidden recurrent
state never includes the optional residual connection.
The same step function runs with NumPy if Numba cannot be imported.
"""

import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"

import json
import warnings
from pathlib import Path

import numpy as np

try:
    from numba import njit
    from numba.typed import List
except Exception as _exc:  # noqa: BLE001 - broken optional installations also use NumPy
    njit = None
    NUMBA_IMPORT_ERROR = str(_exc)
else:
    NUMBA_IMPORT_ERROR = None

# Numba's np.dot uses SciPy's BLAS bindings. Retain a compiled loop path for
# installations with Numba but without SciPy, and NumPy when Numba is absent.
try:
    if njit is not None:
        import scipy.linalg  # noqa: F401
    USE_BLAS = True
except ImportError:
    USE_BLAS = False

(
    DIFF,
    NF,
    DIN,
    IN_ACT,
    KIND,
    START,
    LAYERS,
    PW,
    PB,
    HW,
    HB,
    H2W,
    H2B,
    HEAD_ACT,
    MEAN,
    STD,
    ALPHAS,
    FOLD,
) = range(18)
WI, BI, WH, BH, WIDTH, HIDDEN, RESIDUAL = range(7)


def _jit(function):
    if njit is None:
        return function
    try:
        return njit(cache=True, fastmath=True)(function)
    except RuntimeError as exc:
        if "no locator available" not in str(exc):
            raise
        return njit(cache=False, fastmath=True)(function)


@_jit
def _matvec_blas(x, w, out):
    np.dot(x, w, out)


@_jit
def _matvec_blas_rows(x, w, out):
    np.dot(w, x, out)


@_jit
def _matvec_loops(x, w, out):
    for j in range(w.shape[1]):
        acc = np.float32(0)
        for i in range(w.shape[0]):
            acc += x[i] * w[i, j]
        out[j] = acc


@_jit
def _matvec_loops_rows(x, w, out):
    for j in range(w.shape[0]):
        acc = np.float32(0)
        for i in range(w.shape[1]):
            acc += x[i] * w[j, i]
        out[j] = acc


@_jit
def _sigmoid(x):
    e = np.exp(-abs(x))
    if x >= np.float32(0):
        return np.float32(1) / (np.float32(1) + e)
    return e / (np.float32(1) + e)


@_jit
def _activate(x, kind):
    if kind == 1:
        return max(np.float32(0), x)
    if kind == 2:
        return x * _sigmoid(x)
    if kind == 3:
        return np.tanh(x)
    return x


@_jit
def _step(
    x,
    reset,
    matvec,
    members,
    layers,
    weights,
    vectors,
    mix,
    hidden,
    cell,
    feature_state,
    work,
    output,
):
    if reset:
        hidden[:] = np.float32(0)
        cell[:] = np.float32(0)
    output[:] = np.float32(0)
    for m in range(members.shape[0]):
        desc = members[m]
        f = work[0, : desc[NF]]
        alphas = vectors[desc[ALPHAS]]
        for j in range(112):
            value = x[j]
            f[j] = value
            prev = feature_state[m, 0, j]
            if reset:
                prev = value
            pos = 112
            if desc[DIFF]:
                f[pos + j] = value - prev
                pos += 112
            feature_state[m, 0, j] = value
            for k in range(alphas.size):
                ema = feature_state[m, k + 1, j]
                if reset:
                    ema = value
                ema += alphas[k] * (value - ema)
                feature_state[m, k + 1, j] = ema
                f[pos + k * 112 + j] = value - ema
        if not desc[FOLD]:
            mean = vectors[desc[MEAN]]
            std = vectors[desc[STD]]
            for j in range(f.size):
                f[j] = (f[j] - mean[j]) / std[j]
        current = 0
        width = desc[NF]
        if desc[DIN]:
            width = desc[DIN]
            current = 1
            u = work[current, :width]
            matvec(f, weights[desc[PW]], u)
            bias = vectors[desc[PB]]
            for j in range(width):
                u[j] = _activate(u[j] + bias[j], desc[IN_ACT])
        for index in range(desc[START], desc[START] + desc[LAYERS]):
            layer = layers[index]
            size = layer[HIDDEN]
            gates = (3 if desc[KIND] == 0 else 4) * size
            gi = work[3, :gates]
            gh = work[4, :gates]
            old_h = hidden[index, :size]
            u = work[current, :width]
            matvec(u, weights[layer[WI]], gi)
            matvec(old_h, weights[layer[WH]], gh)
            bi = vectors[layer[BI]]
            bh = vectors[layer[BH]]
            destination = 2 if current == 1 else 1
            out = work[destination, :size]
            for j in range(size):
                if desc[KIND] == 0:
                    r = _sigmoid((gi[j] + bi[j]) + (gh[j] + bh[j]))
                    z = _sigmoid(
                        (gi[size + j] + bi[size + j]) + (gh[size + j] + bh[size + j])
                    )
                    n = np.tanh(
                        (gi[2 * size + j] + bi[2 * size + j])
                        + r * (gh[2 * size + j] + bh[2 * size + j])
                    )
                    h = (np.float32(1) - z) * n + z * old_h[j]
                else:
                    i = _sigmoid((gi[j] + bi[j]) + (gh[j] + bh[j]))
                    forget = _sigmoid(
                        (gi[size + j] + bi[size + j]) + (gh[size + j] + bh[size + j])
                    )
                    g = np.tanh(
                        (gi[2 * size + j] + bi[2 * size + j])
                        + (gh[2 * size + j] + bh[2 * size + j])
                    )
                    o = _sigmoid(
                        (gi[3 * size + j] + bi[3 * size + j])
                        + (gh[3 * size + j] + bh[3 * size + j])
                    )
                    c = forget * cell[index, j] + i * g
                    cell[index, j] = c
                    h = o * np.tanh(c)
                old_h[j] = h
                out[j] = h + u[j] if layer[RESIDUAL] else h
            current = destination
            width = size
        u = work[current, :width]
        if desc[H2W] >= 0:
            middle = work[5, : vectors[desc[HB]].size]
            matvec(u, weights[desc[HW]], middle)
            bias = vectors[desc[HB]]
            for j in range(middle.size):
                middle[j] = _activate(middle[j] + bias[j], desc[HEAD_ACT])
            u = middle
            weight_index, bias_index = desc[H2W], desc[H2B]
        else:
            weight_index, bias_index = desc[HW], desc[HB]
        result = work[6, :2]
        matvec(u, weights[weight_index], result)
        bias = vectors[bias_index]
        for j in range(2):
            # Keep model scaling separate from ensemble weighting, as in torch.
            prediction = (result[j] + bias[j]) * mix[m, 1]
            output[j] += mix[m, 0] * prediction


class Engine:
    def __init__(self, directory):
        directory = Path(directory)
        with (directory / "config.json").open() as stream:
            config = json.load(stream)
        if config["format_version"] != 1:
            raise ValueError("unsupported inference format")
        with np.load(directory / "model.npz", allow_pickle=False) as archive:
            matrices = [
                np.ascontiguousarray(archive[key]) for key in config["matrices"]
            ]
            vectors = [np.ascontiguousarray(archive[key]) for key in config["vectors"]]
        self.backend = (
            "numpy" if njit is None else ("numba-blas" if USE_BLAS else "numba-loops")
        )
        if njit is None:
            warnings.warn(
                f"Numba unavailable; using NumPy: {NUMBA_IMPORT_ERROR}", RuntimeWarning
            )
        else:
            matrices, vectors = List(matrices), List(vectors)
        members = np.asarray(config["members"], dtype=np.int64)
        layers = np.asarray(config["layers"], dtype=np.int64)
        mix = np.asarray(config["mix"], dtype=np.float32)
        hidden = np.zeros((len(layers), config["max_hidden"]), dtype=np.float32)
        cell = np.zeros_like(hidden)
        feature_state = np.zeros(
            (len(members), config["max_ema"] + 1, 112), dtype=np.float32
        )
        work = np.zeros((7, config["workspace_width"]), dtype=np.float32)
        self.output = np.zeros(2, dtype=np.float32)
        # The callable is part of the compiled signature/cache key, so a BLAS
        # cache is never reused after SciPy disappears from the environment.
        layout = config.get("weight_layout", "in_out")
        if layout not in ("in_out", "out_in"):
            raise ValueError("unsupported matrix layout")
        self.weight_layout = layout
        if layout == "out_in":
            matvec = _matvec_blas_rows if USE_BLAS else _matvec_loops_rows
        else:
            matvec = _matvec_blas if USE_BLAS else _matvec_loops
        self.args = (
            matvec,
            members,
            layers,
            matrices,
            vectors,
            mix,
            hidden,
            cell,
            feature_state,
            work,
            self.output,
        )
        self.advance = _step
        zero = np.zeros(112, dtype=np.float32)
        try:
            self.advance(zero, True, *self.args)
        except OSError:
            if njit is None:
                raise
            # Read-only submission/cache locations must not prevent inference.
            self.advance = njit(cache=False, fastmath=True)(_step.py_func)
            self.advance(zero, True, *self.args)
        # mmap inputs have a distinct Numba readonly signature. Warm both so the
        # first actual row never triggers compilation, including in local tests.
        zero.flags.writeable = False
        self.advance(zero, True, *self.args)
        hidden.fill(0)
        cell.fill(0)
        feature_state.fill(0)
        work.fill(0)
        self.output.fill(0)


class PredictionModel:
    def __init__(self, directory):
        self.engine = Engine(directory)
        self.current_seq_ix = None

    def predict(self, data_point):
        reset = data_point.seq_ix != self.current_seq_ix
        self.current_seq_ix = data_point.seq_ix
        self.engine.advance(data_point.state, reset, *self.engine.args)
        if data_point.need_prediction:
            return self.engine.output.copy()
        return None
