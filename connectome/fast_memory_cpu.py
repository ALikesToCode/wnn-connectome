"""Fixed rank-eight error-feedback memory for causal, one-row CPU inference."""
from __future__ import annotations

import numpy as np

from connectome.engine import USE_BLAS, _jit, _step

RANK = 8
BLOCK_ROWS = 16
WINDOW_ROWS = 512
KEY_WEIGHT, QUERY_WEIGHT, VALUE_WEIGHT = 448, 2240, 4032
KEY_BIAS, QUERY_BIAS, VALUE_BIAS = 4928, 4936, 4944
HEAD_WEIGHT, HEAD_BIAS, PARAMETER_SIZE = 4952, 4968, 4970
OUTPUT_START = 5960
STATE_SIZE = 5963


@_jit
def _finish_block(delta, parameters, state):
    """Project completed inputs together; none is read by an earlier prediction."""
    memory = state[:64].reshape(8, 8)
    covariance = state[64:128].reshape(8, 8)
    cross = state[128:192].reshape(8, 8)
    previous_key, work = state[192:200], state[5952:5960]
    features = state[312:3896].reshape(16, 224)
    differences = state[3896:5688].reshape(16, 112)
    keys, values = state[5688:5816].reshape(16, 8), state[5816:5944].reshape(16, 8)
    key_weight = parameters[KEY_WEIGHT:QUERY_WEIGHT].reshape(8, 224)
    value_weight = parameters[VALUE_WEIGHT:KEY_BIAS].reshape(8, 112)
    if USE_BLAS:
        np.dot(features, key_weight.T, keys)
        np.dot(differences, value_weight.T, values)
    else:
        for row in range(16):
            for j in range(8):
                key = value = np.float32(0)
                for i in range(224):
                    key += key_weight[j, i] * features[row, i]
                for i in range(112):
                    value += value_weight[j, i] * differences[row, i]
                keys[row, j], values[row, j] = key, value
    for row in range(16):
        norm = np.float32(1e-6)
        for j in range(8):
            keys[row, j] += parameters[KEY_BIAS + j]
            norm += keys[row, j] * keys[row, j]
            values[row, j] = np.tanh(values[row, j] + parameters[VALUE_BIAS + j])
        norm = np.sqrt(norm)
        for j in range(8):
            keys[row, j] /= norm
        for i in range(8):
            for j in range(8):
                covariance[i, j] += previous_key[i] * previous_key[j]
                cross[i, j] += values[row, i] * previous_key[j]
        previous_key[:] = keys[row]
    for i in range(8):
        for j in range(8):
            correction = np.float32(0)
            if delta:
                for k in range(8):
                    correction += memory[i, k] * covariance[k, j]
            work[j] = (np.float32(.95) * memory[i, j]
                       + np.float32(.5 / BLOCK_ROWS) * (cross[i, j] - correction))
        # Every correction column uses the old row, before replacing that row.
        memory[i, :] = work
    covariance[:] = np.float32(0)
    cross[:] = np.float32(0)


@_jit
def memory_step(raw, reset, delta, parameters, state):
    """Advance state after predicting; a completed block affects the next row."""
    position = 0 if reset else int(state[5962])
    if position == 0:
        state[:200] = np.float32(0)
    row = position % BLOCK_ROWS
    memory = state[:64].reshape(8, 8)
    previous_raw = state[200:312]
    features = state[312:3896].reshape(16, 224)[row]
    differences = state[3896:5688].reshape(16, 112)[row]
    query, work, output = state[5944:5952], state[5952:5960], state[5960:5962]
    for j in range(112):
        value = raw[j]
        difference = np.float32(0) if reset else value - previous_raw[j]
        features[j] = (value - parameters[j]) / parameters[224 + j]
        features[112 + j] = (difference - parameters[112 + j]) / parameters[336 + j]
        differences[j] = features[112 + j]
        previous_raw[j] = value
    query_weight = parameters[QUERY_WEIGHT:VALUE_WEIGHT].reshape(8, 224)
    norm = np.float32(1e-6)
    for j in range(8):
        value = np.float32(0)
        for i in range(224):
            value += query_weight[j, i] * features[i]
        query[j] = value + parameters[QUERY_BIAS + j]
        norm += query[j] * query[j]
    norm = np.sqrt(norm)
    for j in range(8):
        query[j] /= norm
    for i in range(8):
        value = np.float32(0)
        for j in range(8):
            value += memory[i, j] * query[j]
        work[i] = value
    head_weight = parameters[HEAD_WEIGHT:HEAD_BIAS].reshape(2, 8)
    for target in range(2):
        value = parameters[HEAD_BIAS + target]
        for j in range(8):
            value += head_weight[target, j] * work[j]
        output[target] = value
    if row == BLOCK_ROWS - 1:
        _finish_block(delta, parameters, state)
    state[5962] = np.float32((position + 1) % WINDOW_ROWS)


@_jit
def combined_step(raw, reset, delta, matvec, metadata, weights, parameters, base_state,
                  memory_parameters, memory_state):
    """One compiled boundary includes the unchanged GRU step and memory update."""
    _step(raw, reset, matvec, metadata, weights, parameters, base_state)
    memory_step(raw, reset, delta, memory_parameters, memory_state)
    base_state[-2] += memory_state[OUTPUT_START]
    base_state[-1] += memory_state[OUTPUT_START + 1]


def _array(value, shape, name):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite array with shape {shape}")
    return np.ascontiguousarray(value).ravel()


class FastMemoryCPU:
    """Prepared parameters and private streaming state; no target is accepted."""

    def __init__(self, arrays, feature_mean, feature_std, mode="delta"):
        if mode not in ("delta", "hebbian"):
            raise ValueError("mode must be delta or hebbian")
        mean = _array(feature_mean, (224,), "feature_mean")
        std = _array(feature_std, (224,), "feature_std")
        if (std <= 0).any():
            raise ValueError("feature_std must be positive")
        specifications = (("key.weight", (8, 224)), ("query.weight", (8, 224)),
                          ("value.weight", (8, 112)), ("key.bias", (8,)),
                          ("query.bias", (8,)), ("value.bias", (8,)),
                          ("head.weight", (2, 8)), ("head.bias", (2,)))
        if set(arrays) != {name for name, _ in specifications}:
            raise ValueError("projection arrays do not match the fixed rank-eight schema")
        self.parameters = np.concatenate([mean, std, *[_array(arrays[name], shape, name)
                                                     for name, shape in specifications]])
        self.mode, self.delta = mode, mode == "delta"
        self.state = np.zeros(STATE_SIZE, np.float32)
        self.output = self.state[OUTPUT_START:OUTPUT_START + 2]
        self._started = False

    def step(self, raw, reset=False):
        raw = np.asarray(raw, dtype=np.float32)
        if raw.shape != (112,):
            raise ValueError("raw input must contain 112 features")
        memory_step(raw, reset or not self._started, self.delta, self.parameters, self.state)
        self._started = True
        return self.output.copy()


class MemoryPredictionModel:
    """PredictionModel-compatible wrapper with the complete adaptation cost."""

    def __init__(self, base, memory):
        if base.engine.readout is not None:
            raise ValueError("the fixed memory experiment requires no optional readout")
        self.engine, self.memory = base.engine, memory
        self.current_seq_ix = None
        self.args = (memory.delta, *self.engine.args, memory.parameters, memory.state)
        zero = np.zeros(112, np.float32)
        combined_step(zero, True, *self.args)
        zero.flags.writeable = False
        combined_step(zero, True, *self.args)

    def predict(self, data_point):
        reset = data_point.seq_ix != self.current_seq_ix
        self.current_seq_ix = data_point.seq_ix
        combined_step(data_point.state, reset, *self.args)
        if data_point.need_prediction:
            return self.engine.output.copy()
        return None
