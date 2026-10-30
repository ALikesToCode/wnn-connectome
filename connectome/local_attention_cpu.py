"""Fixed two-head local attention over the ordinary GRU's streaming state."""
from __future__ import annotations

import numpy as np

from connectome.engine import (
    DIFF,
    DIN,
    H2W,
    IN_ACT,
    KIND,
    LAYERS,
    NF,
    NORM,
    RESIDUAL,
    USE_BLAS,
    _jit,
    _sigmoid,
    _step,
)

WINDOW, WIDTH, HEADS, HEAD_WIDTH, HIDDEN = 128, 32, 2, 16, 128
PROJECTION_BIAS = 3 * WIDTH * HIDDEN
AGE_BIAS = PROJECTION_BIAS + 3 * WIDTH
OUTPUT_WEIGHT = AGE_BIAS + HEADS * WINDOW
PARAMETER_SIZE = OUTPUT_WEIGHT + 2 * WIDTH
PROJECTED = 2 * WINDOW * WIDTH
CONTEXT = PROJECTED + 3 * WIDTH
LOGITS = CONTEXT + WIDTH
OUTPUT = LOGITS + WINDOW
STATE_SIZE = OUTPUT + 2
ADDED_SHAPES = tuple((f"{name}_proj.{part}", shape)
                     for name in ("q", "k", "v")
                     for part, shape in (("weight", (WIDTH, HIDDEN)), ("bias", (WIDTH,)))) + (
    ("age_bias", (HEADS, WINDOW)), ("out_proj.weight", (2, WIDTH)))


@_jit
def _project(hidden, attention, parameters, projected):
    weights = parameters[:PROJECTION_BIAS].reshape(3 * WIDTH, HIDDEN)
    start = 0 if attention else 2 * WIDTH
    if USE_BLAS:
        np.dot(weights[start:], hidden, projected[start:])
    else:
        for j in range(start, 3 * WIDTH):
            value = np.float32(0)
            for i in range(HIDDEN):
                value += weights[j, i] * hidden[i]
            projected[j] = value
    for j in range(start, 3 * WIDTH):
        projected[j] += parameters[PROJECTION_BIAS + j]
    for j in range(2 * WIDTH, 3 * WIDTH):
        projected[j] *= _sigmoid(projected[j])


@_jit
def _retrieve(position, count, parameters, state):
    keys = state[:WINDOW * WIDTH].reshape(WINDOW, WIDTH)
    values = state[WINDOW * WIDTH:PROJECTED].reshape(WINDOW, WIDTH)
    query = state[PROJECTED:PROJECTED + WIDTH]
    context = state[CONTEXT:LOGITS]
    logits = state[LOGITS:OUTPUT]
    for head in range(HEADS):
        offset = head * HEAD_WIDTH
        maximum = np.float32(-np.inf)
        for age in range(count):
            slot = (position - age) % WINDOW
            logit = np.float32(0)
            for j in range(HEAD_WIDTH):
                logit += query[offset + j] * keys[slot, offset + j]
            logit = logit * np.float32(.25) + parameters[AGE_BIAS + head * WINDOW + age]
            logits[age] = logit
            maximum = max(maximum, logit)
        total = np.float32(0)
        for age in range(count):
            logits[age] = np.exp(logits[age] - maximum)
            total += logits[age]
        for j in range(HEAD_WIDTH):
            value = np.float32(0)
            for age in range(count):
                slot = (position - age) % WINDOW
                value += logits[age] * values[slot, offset + j]
            context[offset + j] = value / total


@_jit
def attention_step(hidden, reset, attention, parameters, state, cursor):
    """Insert the current row before retrieval and evict its oldest predecessor."""
    if reset:
        cursor[:] = 0
    projected = state[PROJECTED:CONTEXT]
    context = state[CONTEXT:LOGITS]
    _project(hidden, attention, parameters, projected)
    if attention:
        position = cursor[0]
        count = min(cursor[1] + 1, WINDOW)
        keys = state[:WINDOW * WIDTH].reshape(WINDOW, WIDTH)
        values = state[WINDOW * WIDTH:PROJECTED].reshape(WINDOW, WIDTH)
        keys[position] = projected[WIDTH:2 * WIDTH]
        values[position] = projected[2 * WIDTH:]
        _retrieve(position, count, parameters, state)
        cursor[0], cursor[1] = (position + 1) % WINDOW, count
    else:
        context[:] = projected[2 * WIDTH:]
    weights = parameters[OUTPUT_WEIGHT:].reshape(2, WIDTH)
    for target in range(2):
        value = np.float32(0)
        for j in range(WIDTH):
            value += weights[target, j] * context[j]
        state[OUTPUT + target] = value


@_jit
def combined_step(raw, reset, matvec, metadata, weights, parameters, base_state,
                  attention, added_parameters, added_state, cursor):
    """One compiled boundary advances the unchanged recurrence and retrieval."""
    _step(raw, reset, matvec, metadata, weights, parameters, base_state)
    attention_step(base_state[HIDDEN:2 * HIDDEN], reset, attention,
                   added_parameters, added_state, cursor)
    base_state[-2] += added_state[OUTPUT]
    base_state[-1] += added_state[OUTPUT + 1]


def _array(value, shape, name):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return np.ascontiguousarray(value).ravel()


class LocalAttentionCPU:
    """Prepared branch parameters and a private, bounded key/value ring."""

    def __init__(self, arrays, arm="attention"):
        if arm not in ("instant", "attention"):
            raise ValueError("arm must be instant or attention")
        if set(arrays) != {name for name, _ in ADDED_SHAPES}:
            raise ValueError("added arrays must match the fixed local-attention schema")
        checked = {name: _array(arrays[name], shape, name) for name, shape in ADDED_SHAPES}
        order = [f"{name}_proj.weight" for name in ("q", "k", "v")]
        order += [f"{name}_proj.bias" for name in ("q", "k", "v")]
        order += ["age_bias", "out_proj.weight"]
        self.parameters = np.concatenate([checked[name] for name in order])
        self.state = np.zeros(STATE_SIZE, np.float32)
        self.cursor = np.zeros(2, np.int64)
        self.output = self.state[OUTPUT:]
        self.arm = arm
        self.args = (arm == "attention", self.parameters, self.state, self.cursor)
        self._started = False

    def step(self, hidden, reset=False):
        hidden = np.asarray(hidden, dtype=np.float32)
        if hidden.shape != (HIDDEN,):
            raise ValueError("hidden input must contain 128 values")
        attention_step(hidden, reset or not self._started, *self.args)
        self._started = True
        return self.output.copy()


def _validate_engine(engine):
    _, metadata, _, parameters, _ = engine.args
    count, layer_start, matrix_start, nlayer, hidden, nema = metadata[0, :6]
    member = metadata[1]
    layers = metadata[layer_start:matrix_start]
    required = {DIFF: 1, NF: 224, DIN: 128, IN_ACT: 2, KIND: 0, LAYERS: 2, H2W: -1}
    if (count != 1 or nlayer != 2 or hidden != 128 or nema != 0
            or engine.weights_dtype != "fp32" or engine.readout is not None
            or any(member[index] != value for index, value in required.items())
            or np.any(layers[:, RESIDUAL]) or np.any(layers[:, NORM])
            or not np.array_equal(parameters[-2:], np.ones(2, np.float32))):
        raise ValueError("local attention requires the ordinary single FP32 GRU128x2 export")


class LocalAttentionPredictionModel:
    """Complete callback: consume warmup, reset by sequence and return private output."""

    def __init__(self, base, branch):
        _validate_engine(base.engine)
        self.engine, self.branch = base.engine, branch
        self.current_seq_ix = None
        self.args = (*self.engine.args, *branch.args)
        zero = np.zeros(112, np.float32)
        combined_step(zero, True, *self.args)
        zero.flags.writeable = False
        combined_step(zero, True, *self.args)
        self.engine.args[-1].fill(0)
        branch.state.fill(0)
        branch.cursor.fill(0)

    def predict(self, data_point):
        reset = data_point.seq_ix != self.current_seq_ix
        self.current_seq_ix = data_point.seq_ix
        combined_step(data_point.state, reset, *self.args)
        return self.engine.output.copy() if data_point.need_prediction else None
