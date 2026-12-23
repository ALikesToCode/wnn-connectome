"""Pure-NumPy deterministic synthetic export fixtures for CPU engine parity and benchmarking.

All weights, normalization statistics, readout coefficients, and input streams
produced here are synthetic (seeded via numpy.random.default_rng) and carry no
competition data or trained model parameters.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from connectome import engine

N_FEATURES = 112
READOUT_N_PHI = 327
ACTIVATIONS = {"none": 0, "relu": 1, "silu": 2, "tanh": 3}
LAYOUT_THRESHOLD_BYTES = 4 * 1024**2

SOLUTION_TEMPLATE = '''"""Stateful CPU submission entry point (synthetic fixture)."""
import hashlib
import importlib.util
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent
_name = "connectome_engine_" + hashlib.sha256(str(_root).encode()).hexdigest()[:16]
if _name not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_name, _root / "connectome_engine.py")
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_name] = _module
    _spec.loader.exec_module(_module)
_Base = sys.modules[_name].PredictionModel


class PredictionModel(_Base):
    def __init__(self):
        super().__init__(_root)
'''


@dataclass(frozen=True)
class SyntheticMemberSpec:
    """Architecture specification for one synthetic ensemble member."""

    rnn: str = "gru"  # "gru" | "lstm"
    feat_diff: bool = True
    ema_alphas: tuple[float, ...] = (0.1, 0.01)
    d_in: int = 128
    in_act: str = "silu"
    hidden: int = 128
    layers: int = 2
    residual: bool = False
    head_hidden: int = 0
    head_act: str = "silu"
    out_scale: float = 1.0
    boundary_norm: str = ""  # "" | "affine" | "layer"
    fold_norm: bool = True

    @property
    def n_feat(self) -> int:
        return N_FEATURES * (1 + int(self.feat_diff) + len(self.ema_alphas))

    def to_model_descriptor(self) -> dict:
        extra = {"boundary_norm": self.boundary_norm} if self.boundary_norm else {}
        return {
            "feat_diff": self.feat_diff,
            "ema_alphas": list(self.ema_alphas),
            "d_in": self.d_in,
            "in_act": self.in_act,
            "rnn": self.rnn,
            "hidden": self.hidden,
            "layers": self.layers,
            "residual": self.residual,
            "head_hidden": self.head_hidden,
            "head_act": self.head_act,
            "out_scale": self.out_scale,
            "extra": extra,
        }


def make_synthetic_rows(num_rows: int, seed: int) -> np.ndarray:
    """Generate deterministic float32 feature rows of shape (num_rows, 112).

    Combines an AR(1) correlated stream with periodic step jumps so diff, EMA,
    and conditional readout features exercise realistic non-trivial ranges.
    """
    if num_rows < 1:
        raise ValueError("num_rows must be >= 1")
    rng = np.random.default_rng(seed)
    innov = rng.standard_normal((num_rows, N_FEATURES), dtype=np.float32)
    rows = np.empty_like(innov)
    state = innov[0] * np.float32(0.5)
    rows[0] = state
    decay = np.float32(0.85)
    scale = np.float32(math.sqrt(1.0 - 0.85 * 0.85))
    for i in range(1, num_rows):
        state = decay * state + scale * innov[i]
        rows[i] = state
    return np.ascontiguousarray(rows, dtype=np.float32)


def _fold_normalisation(
    weight_out_in: np.ndarray,
    bias: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    scaled = weight_out_in.astype(np.float64) / std.astype(np.float64)[None, :]
    correction = scaled @ mean.astype(np.float64)
    bound = (
        np.max(np.abs(scaled) @ np.abs(mean.astype(np.float64)))
        * np.finfo(np.float32).eps
    )
    if (
        not np.isfinite(scaled).all()
        or np.max(np.abs(scaled)) > np.finfo(np.float32).max
        or not np.isfinite(correction).all()
        or bound > 1e-5
    ):
        return weight_out_in, bias, False
    return (
        scaled.astype(np.float32),
        (bias.astype(np.float64) - correction).astype(np.float32),
        True,
    )


def _init_linear(rng: np.random.Generator, out_dim: int, in_dim: int) -> tuple[np.ndarray, np.ndarray]:
    scale = np.float32(1.0 / math.sqrt(max(1, in_dim)))
    weight = (rng.standard_normal((out_dim, in_dim), dtype=np.float32) * scale).astype(np.float32)
    bias = (rng.standard_normal(out_dim, dtype=np.float32) * np.float32(0.05)).astype(np.float32)
    return weight, bias


def _add_synthetic_member(
    spec: SyntheticMemberSpec,
    ensemble_weight: float,
    rng: np.random.Generator,
    config: dict,
    arrays: dict[str, np.ndarray],
) -> None:
    if spec.rnn not in ("gru", "lstm"):
        raise ValueError(f"unsupported rnn: {spec.rnn}")
    if spec.in_act not in ACTIVATIONS or spec.head_act not in ACTIVATIONS:
        raise ValueError("unsupported activation")
    if spec.boundary_norm not in ("", "affine", "layer"):
        raise ValueError(f"unsupported boundary_norm: {spec.boundary_norm}")
    if spec.layers < 1 or spec.hidden < 1 or spec.d_in < 0 or spec.head_hidden < 0:
        raise ValueError("invalid layer/width dimensions")

    def add_vector(value: np.ndarray) -> int:
        index = len(config["vectors"])
        key = f"v{index:04d}"
        config["vectors"].append(key)
        arrays[key] = np.ascontiguousarray(value, dtype=np.float32)
        return index

    def add_linear(weight_out_in: np.ndarray, bias: np.ndarray) -> tuple[int, int]:
        index = len(config["matrices"])
        key = f"w{index:04d}"
        config["matrices"].append(key)
        # Initial layout matches connectome/export.py: (in, out) before _select_layout.
        arrays[key] = np.ascontiguousarray(weight_out_in.T, dtype=np.float32)
        return index, add_vector(bias)

    nf = spec.n_feat
    feat_mean = rng.normal(0.05, 0.25, nf).astype(np.float32)
    feat_std = rng.uniform(0.6, 1.5, nf).astype(np.float32)
    ema_alphas = np.asarray(spec.ema_alphas, dtype=np.float32)

    desc = [-1] * 18
    desc[engine.DIFF] = int(spec.feat_diff)
    desc[engine.NF] = nf
    desc[engine.DIN] = spec.d_in
    desc[engine.IN_ACT] = ACTIVATIONS[spec.in_act]
    desc[engine.HEAD_ACT] = ACTIVATIONS[spec.head_act]
    desc[engine.KIND] = int(spec.rnn == "lstm")
    desc[engine.START] = len(config["layers"])
    desc[engine.LAYERS] = spec.layers
    desc[engine.MEAN] = add_vector(feat_mean)
    desc[engine.STD] = add_vector(feat_std)
    desc[engine.ALPHAS] = add_vector(ema_alphas)
    desc[engine.FOLD] = 0

    gates = 3 if spec.rnn == "gru" else 4
    can_fold = spec.fold_norm and (spec.d_in > 0 or not (spec.residual and spec.hidden == nf))

    width = nf
    if spec.d_in > 0:
        inp_w, inp_b = _init_linear(rng, spec.d_in, nf)
        if can_fold:
            inp_w, inp_b, folded = _fold_normalisation(inp_w, inp_b, feat_mean, feat_std)
            desc[engine.FOLD] = int(folded)
        desc[engine.PW], desc[engine.PB] = add_linear(inp_w, inp_b)
        width = spec.d_in

    for layer_index in range(spec.layers):
        wi_w, wi_b = _init_linear(rng, gates * spec.hidden, width)
        wh_w, wh_b = _init_linear(rng, gates * spec.hidden, spec.hidden)
        if layer_index == 0 and spec.d_in == 0 and can_fold:
            wi_w, wi_b, folded = _fold_normalisation(wi_w, wi_b, feat_mean, feat_std)
            desc[engine.FOLD] = int(folded)
        wi, bi = add_linear(wi_w, wi_b)
        wh, bh = add_linear(wh_w, wh_b)
        layer = [wi, bi, wh, bh, width, spec.hidden, int(spec.residual and width == spec.hidden)]
        if spec.boundary_norm:
            config["boundary_norm_version"] = 1
            gamma = rng.uniform(0.75, 1.25, width).astype(np.float32)
            beta = rng.normal(0.0, 0.08, width).astype(np.float32)
            layer.extend(
                [
                    1 if spec.boundary_norm == "affine" else 2,
                    add_vector(gamma),
                    add_vector(beta),
                ]
            )
        config["layers"].append(layer)
        width = spec.hidden

    if spec.head_hidden > 0:
        h1_w, h1_b = _init_linear(rng, spec.head_hidden, width)
        h2_w, h2_b = _init_linear(rng, 2, spec.head_hidden)
        desc[engine.HW], desc[engine.HB] = add_linear(h1_w, h1_b)
        desc[engine.H2W], desc[engine.H2B] = add_linear(h2_w, h2_b)
    else:
        h_w, h_b = _init_linear(rng, 2, width)
        desc[engine.HW], desc[engine.HB] = add_linear(h_w, h_b)

    config["models"].append(spec.to_model_descriptor())
    config["members"].append(desc)
    config["mix"].append([float(ensemble_weight), float(spec.out_scale)])
    config["max_hidden"] = max(config["max_hidden"], spec.hidden)
    config["max_ema"] = max(config["max_ema"], len(spec.ema_alphas))
    config["workspace_width"] = max(
        config["workspace_width"], nf, spec.d_in, 4 * spec.hidden, spec.head_hidden
    )


def _select_layout(config: dict, arrays: dict[str, np.ndarray], weight_layout: str) -> None:
    size = sum(arrays[key].nbytes for key in config["matrices"])
    if weight_layout == "auto":
        use_out_in = (
            size > LAYOUT_THRESHOLD_BYTES
            or config["weights_dtype"] != "fp32"
            or config["gate_layout"] == "fused"
        )
        chosen = "out_in" if use_out_in else "in_out"
    elif weight_layout in ("in_out", "out_in"):
        if weight_layout == "in_out" and (
            config["weights_dtype"] != "fp32" or config["gate_layout"] == "fused"
        ):
            raise ValueError("bf16, int8, and fused gate layouts require out_in weight layout")
        chosen = weight_layout
    else:
        raise ValueError(f"unsupported weight_layout: {weight_layout}")

    config["weight_layout"] = chosen
    if chosen == "out_in":
        for key in config["matrices"]:
            arrays[key] = np.ascontiguousarray(arrays[key].T)


def _fuse_gates(config: dict, arrays: dict[str, np.ndarray]) -> None:
    config["matrix_splits"] = [0] * len(config["matrices"])
    if config["gate_layout"] != "fused":
        return
    for member in config["members"]:
        for index in range(member[engine.START], member[engine.START] + member[engine.LAYERS]):
            layer = config["layers"][index]
            wi, wh = layer[engine.WI], layer[engine.WH]
            ki, kh = config["matrices"][wi], config["matrices"][wh]
            arrays[ki] = np.concatenate((arrays[ki], arrays[kh]), axis=1)
            arrays[kh] = np.empty((0, 0), np.float32)
            layer[engine.WH] = -1
            if member[engine.KIND] == 0:
                config["matrix_splits"][wi] = layer[engine.WIDTH]
            config["workspace_width"] = max(
                config["workspace_width"],
                8 * layer[engine.HIDDEN],
                layer[engine.WIDTH] + layer[engine.HIDDEN],
            )


def _quantize(config: dict, arrays: dict[str, np.ndarray]) -> None:
    dtype = config["weights_dtype"]
    config["scales"] = []
    for index, key in enumerate(config["matrices"]):
        w = arrays[key]
        scale_key = None
        if dtype == "bf16":
            bits = w.view(np.uint32)
            rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)
            arrays[key] = (rounded >> 16).astype(np.uint16)
            if np.any((arrays[key] & 0x7FFF) == 0x7F80):
                raise ValueError("bf16 weights overflow; use fp32")
        elif dtype == "int8":
            maximum = np.max(np.abs(w), axis=1) if w.size else np.empty(0, np.float32)
            scale = np.maximum(maximum / np.float32(127), np.finfo(np.float32).tiny)
            scale_key = f"s{index:04d}"
            arrays[scale_key] = scale
            arrays[key] = np.clip(np.rint(w / scale[:, None]), -127, 127).astype(np.int8)
        config["scales"].append(scale_key)


def _make_synthetic_readout(rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {
        "xmean": rng.normal(0.0, 0.1, N_FEATURES).astype(np.float32),
        "xstd": rng.uniform(0.7, 1.4, N_FEATURES).astype(np.float32),
        "signs": rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=N_FEATURES),
        "fmean": rng.normal(0.0, 0.05, READOUT_N_PHI).astype(np.float32),
        "fstd": rng.uniform(0.8, 1.5, READOUT_N_PHI).astype(np.float32),
        "coef": (0.015 * rng.standard_normal((2, READOUT_N_PHI + 1))).astype(np.float32),
    }


def export_synthetic_submission(
    specs: list[SyntheticMemberSpec],
    weights: list[float],
    out_dir: str | Path,
    *,
    seed: int,
    weights_dtype: str = "fp32",
    gate_layout: str = "separate",
    weight_layout: str = "auto",
    include_readout: bool = False,
) -> Path:
    """Create a self-contained synthetic CPU submission directory without torch."""
    if not specs or len(specs) != len(weights):
        raise ValueError("provide one weight per member of a nonempty ensemble")
    if weights_dtype not in ("fp32", "bf16", "int8"):
        raise ValueError(f"unsupported weights_dtype: {weights_dtype}")
    if gate_layout not in ("separate", "fused"):
        raise ValueError(f"unsupported gate_layout: {gate_layout}")

    rng = np.random.default_rng(seed)
    config: dict = {
        "format_version": 1,
        "weights_dtype": weights_dtype,
        "gate_layout": gate_layout,
        "synthetic_fixture": {
            "is_synthetic": True,
            "seed": int(seed),
            "note": (
                "Deterministic synthetic weights and inputs for runtime parity and "
                "benchmarking only; never attribute to competition accuracy or runtime."
            ),
            "specs": [asdict(s) for s in specs],
        },
        "models": [],
        "members": [],
        "layers": [],
        "mix": [],
        "matrices": [],
        "vectors": [],
        "max_hidden": 0,
        "max_ema": 0,
        "workspace_width": 2,
    }
    arrays: dict[str, np.ndarray] = {}
    for spec, weight in zip(specs, weights):
        _add_synthetic_member(spec, float(weight), rng, config, arrays)
    _select_layout(config, arrays, weight_layout)
    _fuse_gates(config, arrays)
    _quantize(config, arrays)

    readout_arrays = None
    if include_readout:
        readout_arrays = _make_synthetic_readout(rng)
        config["readout"] = "readout.npz"

    directory = Path(out_dir)
    for name in ("solution.py", "connectome_engine.py", "config.json", "model.npz", "readout.npz"):
        if (directory / name).exists():
            raise FileExistsError(directory / name)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "solution.py").write_text(SOLUTION_TEMPLATE)
    (directory / "connectome_engine.py").write_text(Path(engine.__file__).read_text())
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    np.savez(directory / "model.npz", **arrays)
    if readout_arrays is not None:
        np.savez(directory / "readout.npz", **readout_arrays)
    return directory
