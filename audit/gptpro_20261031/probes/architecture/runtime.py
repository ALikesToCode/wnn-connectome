"""Torch-free NumPy/Numba inference for the experimental GRU+delta export."""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import sys

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        return lambda f: f

try:
    if HAS_NUMBA:
        import scipy.linalg
    USE_BLAS = True
except ImportError:
    USE_BLAS = False


@njit(cache=True)
def _matvec_blas(x, w, out):
    np.dot(x, w, out)


@njit(cache=True)
def _matvec_loops(x, w, out):
    for j in range(w.shape[1]):
        value = np.float32(0)
        for i in range(w.shape[0]):
            value += x[i]*w[i, j]
        out[j] = value


@njit(cache=True)
def _sigmoid(x):
    if x >= 0:
        return np.float32(1 / (1 + math.exp(-x)))
    e = math.exp(x)
    return np.float32(e / (1 + e))


@njit(cache=True)
def branch_step(x, reset, matvec, mean, std, weight, bias, head, signed, eps, erase_max, min_decay,
                previous, memory, features, projected, output, correction):
    H, D = memory.shape[:2]
    HD = H * D
    for j in range(112):
        features[j] = (x[j] - mean[j]) / std[j]
        delta = np.float32(0) if reset else x[j] - previous[j]
        features[j + 112] = (delta - mean[j + 112]) / std[j + 112]
        previous[j] = x[j]
    if reset:
        memory[:] = 0
    matvec(features, weight, projected)
    for i in range(len(projected)):
        projected[i] += bias[i]
    for h in range(H):
        q0, k0, v0 = h * D, HD + h * D, 2 * HD + h * D
        nq, nk = np.float32(0), np.float32(0)
        for j in range(D):
            nq += projected[q0+j] * projected[q0+j]
            nk += projected[k0+j] * projected[k0+j]
        nq, nk = max(np.float32(math.sqrt(nq)), eps), max(np.float32(math.sqrt(nk)), eps)
        for j in range(D):
            projected[q0+j] /= nq
            projected[k0+j] /= nk
        alpha = np.float32(math.exp(-min_decay)) * _sigmoid(-projected[3 * HD + h])
        z = projected[3 * HD + H + h]
        write = _sigmoid(z)
        erase = erase_max * _sigmoid(np.float32(erase_max/(2*erase_max-1))*z - np.float32(math.log(2*erase_max-1))) if signed else write
        for i in range(D):
            for j in range(D):
                memory[h, i, j] *= alpha
        for j in range(D):
            predicted = np.float32(0)
            for i in range(D):
                predicted += projected[k0+i] * memory[h, i, j]
            update = write * np.float32(math.tanh(projected[v0+j])) - erase * predicted
            out = np.float32(0)
            for i in range(D):
                memory[h, i, j] += projected[k0+i] * update
                out += projected[q0+i] * memory[h, i, j]
            output[h * D + j] = out
    matvec(output, head, correction)


def _base_engine(directory):
    path = Path(directory) / "base" / "connectome_engine.py"
    # Distinct module names allow independent exports in one process.
    import hashlib
    name = "architecture_base_" + hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].Engine(Path(directory) / "base")


class PredictionModel:
    def __init__(self, directory):
        directory = Path(directory)
        self.base = _base_engine(directory)
        config = json.loads((directory / "architecture.json").read_text())
        if config["format"] != "connectome_architecture_cpu_v2":
            raise ValueError("unsupported architecture format")
        with np.load(directory / "branch.npz", allow_pickle=False) as data:
            self.arrays = tuple(np.ascontiguousarray(data[k], dtype=np.float32)
                                for k in ("mean", "std", "weight", "bias", "head"))
        H, D = config["heads"], config["width"]
        self.previous = np.zeros(112, np.float32)
        self.memory = np.zeros((H, D, D), np.float32)
        self.features = np.zeros(224, np.float32)
        self.projected = np.zeros(3*H*D+2*H, np.float32)
        self.output = np.zeros(H*D, np.float32)
        self.correction = np.zeros(2, np.float32)
        self.args = (_matvec_blas if USE_BLAS else _matvec_loops, *self.arrays, config["mode"] == "signed", np.float32(config["norm_eps"]),
                     np.float32(config["erase_max"]), np.float32(config["min_decay"]),
                     self.previous, self.memory, self.features, self.projected, self.output, self.correction)
        self.current_seq_ix = None
        self.advance = branch_step
        # Warm writable and readonly row signatures, as in the base engine.
        x = np.zeros(112, np.float32)
        try:
            self.advance(x, True, *self.args)
        except OSError:
            if not HAS_NUMBA:
                raise
            self.advance = njit(cache=False)(branch_step.py_func)
            self.advance(x, True, *self.args)
        x.flags.writeable = False
        self.advance(x, True, *self.args)
        self.memory.fill(0)

    def predict(self, data_point):
        reset = data_point.seq_ix != self.current_seq_ix
        self.current_seq_ix = data_point.seq_ix
        self.base.advance(data_point.state, reset, *self.base.args)
        self.advance(data_point.state, reset, *self.args)
        if data_point.need_prediction:
            return self.base.output + self.correction
        return None
