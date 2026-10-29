"""Submission runtime: compact weights and float32 streaming state.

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
NORM, NORM_WEIGHT, NORM_BIAS = range(7, 10)
ALPHA_COUNT, HEAD_WIDTH = 18, 19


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
def _matvec_blas(x, w, matrix, parameters, out):
    start, ni, no = matrix[:3]
    np.dot(x, w[start : start + ni * no].reshape(ni, no), out)


@_jit
def _matvec_blas_rows(x, w, matrix, parameters, out):
    if matrix[4]:
        _matvec_fused_fp32(x, w, matrix, parameters, out)
        return
    start, ni, no = matrix[:3]
    np.dot(w[start : start + ni * no].reshape(no, ni), x, out)


@_jit
def _matvec_loops(x, w, matrix, parameters, out):
    start, ni, no = matrix[:3]
    values = w[start : start + ni * no].reshape(ni, no)
    for j in range(no):
        acc = np.float32(0)
        for i in range(ni):
            acc += x[i] * values[i, j]
        out[j] = acc


@_jit
def _matvec_loops_rows(x, w, matrix, parameters, out):
    if matrix[4]:
        _matvec_fused_fp32(x, w, matrix, parameters, out)
        return
    start, ni, no = matrix[:3]
    values = w[start : start + ni * no].reshape(no, ni)
    for j in range(no):
        acc = np.float32(0)
        for i in range(ni):
            acc += x[i] * values[j, i]
        out[j] = acc


@_jit
def _matvec_fused_fp32(x, w, matrix, parameters, out):
    start, ni, no, _, split = matrix[:5]
    values = w[start : start + ni * no].reshape(no, ni)
    for j in range(no):
        first = np.float32(0)
        second = np.float32(0)
        for i in range(split):
            first += values[j, i] * x[i]
        for i in range(split, ni):
            index = np.uint64(i)
            second += values[j, index] * x[index]
        out[j], out[no + j] = first, second


def _compact_matvec(bfloat):
    # The closure is a compile-time constant, so there is no dtype branch in
    # the SIMD reduction. Both storage types accumulate entirely in float32.
    @_jit
    def matvec(x, w, matrix, parameters, out):
        start, ni, no, scale, split = matrix[:5]
        # A shaped view gives LLVM nonnegative induction indices. Adding a
        # signed metadata offset to each flat load retains Python negative-index
        # handling in the reduction and can prevent useful SIMD code generation.
        values = w[start : start + ni * no].reshape(no, ni)
        for j in range(no):
            acc = np.float32(0)
            end = split if split else ni
            for i in range(end):
                raw = values[j, i]
                if bfloat:
                    value = np.uint32(np.uint32(raw) << 16).view(np.float32)
                else:
                    value = np.float32(raw)
                acc += value * x[i]
            out[j] = acc if bfloat else acc * parameters[scale + j]
            if split:
                acc = np.float32(0)
                for i in range(split, ni):
                    index = np.uint64(i)
                    raw = values[j, index]
                    if bfloat:
                        value = np.uint32(np.uint32(raw) << 16).view(np.float32)
                    else:
                        value = np.float32(raw)
                    acc += value * x[index]
                out[no + j] = acc if bfloat else acc * parameters[scale + j]

    return matvec


_matvec_bf16 = _compact_matvec(True)
_matvec_int8 = _compact_matvec(False)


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
def _normalize_boundary(u, kind, weight, bias):
    """Transform work storage only; the persistent recurrent state is separate."""
    mean, inverse = np.float32(0), np.float32(1)
    if kind == 2:
        total = 0.0
        for j in range(u.size):
            total += np.float64(u[j])
        mean = np.float32(total / u.size)
        variance = 0.0
        for j in range(u.size):
            centered = np.float64(u[j]) - np.float64(mean)
            variance += centered * centered
        inverse = np.float32(1.0 / np.sqrt(variance / u.size + 1e-5))
    for j in range(u.size):
        u[j] = ((u[j] - mean) * inverse) * weight[j] + bias[j]


@_jit
def _step(
    x,
    reset,
    matvec,
    metadata,
    weights,
    parameters,
    state,
):
    count, layer_start, matrix_start, nlayer, hsize, nema, workspace = metadata[0, :7]
    members = metadata[1 : count + 1]
    layers = metadata[layer_start:matrix_start]
    matrices = metadata[matrix_start:]
    pos = nlayer * hsize
    hidden = state[:pos].reshape(nlayer, hsize)
    cell = state[pos : 2 * pos].reshape(nlayer, hsize)
    fstart = 2 * pos
    fstop = fstart + count * (nema + 1) * 112
    feature_state = state[fstart:fstop].reshape(count, nema + 1, 112)
    work = state[fstop : fstop + 7 * workspace].reshape(7, workspace)
    output = state[-2:]
    mix = parameters[-2 * count :].reshape(count, 2)
    if reset:
        hidden[:] = np.float32(0)
        cell[:] = np.float32(0)
    output[:] = np.float32(0)
    for m in range(members.shape[0]):
        desc = members[m]
        f = work[0, : desc[NF]]
        alphas = parameters[desc[ALPHAS] : desc[ALPHAS] + desc[ALPHA_COUNT]]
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
            mean = parameters[desc[MEAN] : desc[MEAN] + desc[NF]]
            std = parameters[desc[STD] : desc[STD] + desc[NF]]
            for j in range(f.size):
                f[j] = (f[j] - mean[j]) / std[j]
        current = 0
        width = desc[NF]
        if desc[DIN]:
            width = desc[DIN]
            current = 1
            u = work[current, :width]
            matvec(f, weights, matrices[desc[PW]], parameters, u)
            bias = parameters[desc[PB] : desc[PB] + width]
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
            if layer[NORM]:
                gamma = parameters[layer[NORM_WEIGHT] : layer[NORM_WEIGHT] + width]
                beta = parameters[layer[NORM_BIAS] : layer[NORM_BIAS] + width]
                _normalize_boundary(u, layer[NORM], gamma, beta)
            if layer[WH] < 0:
                joined = work[6, : width + size]
                joined[:width], joined[width:] = u, old_h
                if desc[KIND] == 0:
                    both = work[3, : 2 * gates]
                    matvec(joined, weights, matrices[layer[WI]], parameters, both)
                    gh = both[gates:]
                else:
                    matvec(joined, weights, matrices[layer[WI]], parameters, gi)
                    gh[:] = np.float32(0)
            else:
                matvec(u, weights, matrices[layer[WI]], parameters, gi)
                matvec(old_h, weights, matrices[layer[WH]], parameters, gh)
            bi = parameters[layer[BI] : layer[BI] + gates]
            bh = parameters[layer[BH] : layer[BH] + gates]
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
            middle = work[5, : desc[HEAD_WIDTH]]
            matvec(u, weights, matrices[desc[HW]], parameters, middle)
            bias = parameters[desc[HB] : desc[HB] + middle.size]
            for j in range(middle.size):
                middle[j] = _activate(middle[j] + bias[j], desc[HEAD_ACT])
            u = middle
            weight_index, bias_index = desc[H2W], desc[H2B]
        else:
            weight_index, bias_index = desc[HW], desc[HB]
        result = work[6, :2]
        matvec(u, weights, matrices[weight_index], parameters, result)
        bias = parameters[bias_index : bias_index + 2]
        for j in range(2):
            # Keep model scaling separate from ensemble weighting, as in torch.
            prediction = (result[j] + bias[j]) * mix[m, 1]
            output[j] += mix[m, 0] * prediction


def _readout(x, p, xmean, xstd, signs, fmean, fstd, coef, phi, out):
    """Conditional readout of connectome.readout for one row: out = clip(p + c0 + C . clip(z(phi), 20), 2)."""
    for inst in range(2):
        off = 52 * inst
        k = 7 + 32 * inst
        sb = 0.0
        sa = 0.0
        mb = 0.0
        ma = 0.0
        zb = 0.0
        za = 0.0
        for j in range(22):
            c = off + 22 + j
            vz = (x[c] - xmean[c]) / xstd[c]
            v = np.exp(min(max(vz, -4.0), 4.0))
            if j < 11:
                sb += v
                mb = max(mb, v)
                zb += vz
            else:
                sa += v
                ma = max(ma, v)
                za += vz
        phi[k] = sb / (sb + sa)
        phi[k + 1] = np.log(sb / sa)
        phi[k + 2] = mb / sb
        phi[k + 3] = ma / sa
        phi[k + 4] = zb / 11.0
        phi[k + 5] = za / 11.0
        qs = 0.0
        qb = 0.0
        qmax = -1e300
        qmin = 1e300
        for j in range(22):
            c = off + j
            q = (x[c] - xmean[c]) / xstd[c] * signs[c]
            phi[k + 6 + j] = q
            qs += q
            if j < 11:
                qb += q
            qmax = max(qmax, q)
            qmin = min(qmin, q)
        common = qs / 22.0
        ss = 0.0
        for j in range(22):
            phi[k + 6 + j] -= common
            ss += phi[k + 6 + j] * phi[k + 6 + j]
        phi[k + 28] = common
        phi[k + 29] = qb / 11.0 - (qs - qb) / 11.0
        phi[k + 30] = np.sqrt(ss / 22.0)
        phi[k + 31] = qmax - qmin
    p0 = min(max(p[0], -2.0), 2.0)
    p1 = min(max(p[1], -2.0), 2.0)
    phi[0] = p0
    phi[1] = p1
    phi[2] = p0 * p0
    phi[3] = p1 * p1
    phi[4] = p0 * p1
    phi[5] = p0 * p0 * p0
    phi[6] = p1 * p1 * p1
    for j in range(64):
        g = phi[7 + j]
        phi[71 + j] = p0 * g
        phi[135 + j] = p1 * g
        phi[199 + j] = abs(g)
        phi[263 + j] = g * g
    for t in range(2):
        acc = coef[t, 0]
        for j in range(phi.shape[0]):
            acc += coef[t, j + 1] * min(max((phi[j] - fmean[j]) / fstd[j], -20.0), 20.0)
        out[t] = min(max(p[t] + acc, -2.0), 2.0)


_readout_jit = _jit(_readout)


def _validate_boundary_layers(config, vectors):
    """Accept legacy rows or the explicitly versioned per-GRU-input extension."""
    version = config.get("boundary_norm_version")
    if version is not None and (type(version) is not int or version != 1):
        raise ValueError("unsupported boundary normalization format")
    if version is None and any(model.get("extra", {}).get("boundary_norm")
                               for model in config.get("models", [])):
        raise ValueError("boundary normalization format version is missing")
    for original in config["layers"]:
        if len(original) == 7:
            continue
        if (version != 1 or len(original) != 10 or type(original[NORM]) is not int
                or original[NORM] not in (1, 2)):
            raise ValueError("invalid boundary normalization layer metadata")
        width = original[WIDTH]
        for field in (NORM_WEIGHT, NORM_BIAS):
            index = original[field]
            if (type(index) is not int or not 0 <= index < len(vectors)
                    or vectors[index].shape != (width,) or vectors[index].dtype != np.float32
                    or not np.isfinite(vectors[index]).all()):
                raise ValueError("invalid boundary normalization parameter vector")
    if version == 1:
        if len(config.get("models", [])) != len(config["members"]):
            raise ValueError("boundary normalization requires model descriptors")
        for member, model in zip(config["members"], config["models"]):
            mode = model.get("extra", {}).get("boundary_norm", "")
            if mode not in ("", "affine", "layer"):
                raise ValueError("unsupported boundary normalization mode")
            kind = {"": 0, "affine": 1, "layer": 2}[mode]
            for index in range(member[START], member[START] + member[LAYERS]):
                row = config["layers"][index]
                if (row[NORM] if len(row) == 10 else 0) != kind:
                    raise ValueError("boundary normalization descriptor differs from layer metadata")


def _buffers(config, matrices, vectors, scales):
    """Flatten legacy/export arrays once; the row call unboxes four arrays."""
    _validate_boundary_layers(config, vectors)
    count, nlayer = len(config["members"]), len(config["layers"])
    matrix_start = 1 + count + nlayer
    metadata = np.zeros((matrix_start + len(matrices), 20), dtype=np.int64)
    metadata[0, :7] = (
        count,
        count + 1,
        matrix_start,
        nlayer,
        config["max_hidden"],
        config["max_ema"],
        config["workspace_width"],
    )
    offsets = np.cumsum([0] + [v.size for v in vectors], dtype=np.int64)
    for m, original in enumerate(config["members"]):
        desc = metadata[1 + m]
        desc[:18] = original
        desc[ALPHA_COUNT] = vectors[desc[ALPHAS]].size
        desc[HEAD_WIDTH] = vectors[desc[HB]].size
        for field in (PB, HB, H2B, MEAN, STD, ALPHAS):
            if desc[field] >= 0:
                desc[field] = offsets[desc[field]]
    for index, original in enumerate(config["layers"]):
        layer = metadata[count + 1 + index]
        layer[:len(original)] = original
        layer[BI], layer[BH] = offsets[layer[BI]], offsets[layer[BH]]
        if layer[NORM]:
            layer[NORM_WEIGHT], layer[NORM_BIAS] = offsets[layer[NORM_WEIGHT]], offsets[layer[NORM_BIAS]]
    start, scale_start = 0, int(offsets[-1])
    for index, (w, scale) in enumerate(zip(matrices, scales)):
        no, ni = w.shape if config.get("weight_layout") == "out_in" else w.shape[::-1]
        split = config.get("matrix_splits", [0] * len(matrices))[index]
        metadata[matrix_start + index, :5] = start, ni, no, scale_start, split
        start += w.size
        scale_start += scale.size
    parameters = np.concatenate(
        vectors + scales + [np.asarray(config["mix"], np.float32).ravel()]
    )
    weights = np.concatenate([w.ravel() for w in matrices])
    state = np.zeros(
        2 * nlayer * config["max_hidden"]
        + count * (config["max_ema"] + 1) * 112
        + 7 * config["workspace_width"]
        + 2,
        dtype=np.float32,
    )
    return metadata, weights, parameters, state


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
            scales = [
                np.ascontiguousarray(archive[key]) if key else np.empty(0, np.float32)
                for key in config.get("scales", [None] * len(matrices))
            ]
        dtype = config.get("weights_dtype", "fp32")
        if dtype not in ("fp32", "bf16", "int8"):
            raise ValueError("unsupported weight dtype")
        self.weights_dtype = dtype
        # The optional NumPy path expands once at initialization, never per row.
        if njit is None and dtype != "fp32":
            if dtype == "bf16":
                matrices = [
                    (w.astype(np.uint32) << 16).view(np.float32) for w in matrices
                ]
            else:
                matrices = [
                    w.astype(np.float32) * s[:, None] for w, s in zip(matrices, scales)
                ]
        self.backend = (
            "numpy" if njit is None else ("numba-blas" if USE_BLAS else "numba-loops")
        )
        if njit is not None and dtype != "fp32":
            self.backend = f"numba-{dtype}"
        if njit is None:
            warnings.warn(
                f"Numba unavailable; using NumPy: {NUMBA_IMPORT_ERROR}", RuntimeWarning
            )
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
        if njit is not None and dtype != "fp32":
            matvec = _matvec_bf16 if dtype == "bf16" else _matvec_int8
        buffers = _buffers(config, matrices, vectors, scales)
        self.args = (matvec, *buffers)
        self.output = buffers[-1][-2:]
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
        # optional conditional readout (connectome.readout), applied to rows that need a prediction
        self.readout = None
        if config.get("readout"):
            with np.load(directory / config["readout"], allow_pickle=False) as archive:
                self.readout = tuple(
                    np.ascontiguousarray(archive[key], dtype=np.float64)
                    for key in ("xmean", "xstd", "signs", "fmean", "fstd", "coef")
                )
            self.readout_phi = np.zeros(len(self.readout[3]), np.float64)
            self.readout_out = np.zeros(2, np.float32)
            self.apply_readout = _readout_jit
            try:
                self.apply_readout(zero, self.output, *self.readout, self.readout_phi, self.readout_out)
            except OSError:
                if njit is None:
                    raise
                self.apply_readout = njit(cache=False, fastmath=True)(_readout)
                self.apply_readout(zero, self.output, *self.readout, self.readout_phi, self.readout_out)
            writable = np.zeros(112, dtype=np.float32)
            self.apply_readout(writable, self.output, *self.readout, self.readout_phi, self.readout_out)
        buffers[-1].fill(0)


class PredictionModel:
    def __init__(self, directory):
        self.engine = Engine(directory)
        self.current_seq_ix = None

    def predict(self, data_point):
        reset = data_point.seq_ix != self.current_seq_ix
        self.current_seq_ix = data_point.seq_ix
        self.engine.advance(data_point.state, reset, *self.engine.args)
        if data_point.need_prediction:
            engine = self.engine
            if engine.readout is not None:
                engine.apply_readout(
                    data_point.state, engine.output, *engine.readout, engine.readout_phi, engine.readout_out
                )
                return engine.readout_out.copy()
            return engine.output.copy()
        return None
