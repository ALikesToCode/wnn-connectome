"""Export SeqModel checkpoints into a self-contained CPU submission directory."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from connectome import engine
from connectome.model import ModelConfig, SeqModel

ACTIVATIONS = {"none": 0, "relu": 1, "silu": 2, "tanh": 3}
# Core-4 whole-working-set GEMV measurements favor output-major BLAS above
# 4 MiB, input-major below. Export fixes the choice to preserve repeatability;
# runtime timing-based selection could change the rounding order between runs.
LAYOUT_THRESHOLD_BYTES = 4 * 1024**2
SOLUTION = '''"""Stateful CPU submission entry point."""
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


def _validate(cfg, state):
    if cfg.rnn == "mingru":
        raise ValueError("mingru is unsupported by the CPU runtime; an exact NumPy/Numba recurrence is not implemented")
    if (
        cfg.rnn not in ("gru", "lstm")
        or cfg.in_act not in ACTIVATIONS
        or cfg.head_act not in ACTIVATIONS
    ):
        raise ValueError("unsupported RNN or activation")
    if cfg.layers < 1 or cfg.hidden < 1 or cfg.d_in < 0 or cfg.head_hidden < 0:
        raise ValueError("invalid model widths or layer count")
    unsupported = sorted(k for k in ("events", "anchor", "in_mlp", "event_rnn", "fe_xs", "fe_vol", "fe_evd", "fe_ext", "fe_ofi", "book_encoder", "hist_readout", "instrument_memory", "input_interaction", "causal_scale", "in_squash") if cfg.extra.get(k))
    if unsupported:
        raise ValueError(f"the CPU engine does not implement {', '.join(unsupported)} yet")
    if (
        not math.isfinite(cfg.out_scale)
        or abs(cfg.out_scale) > np.finfo(np.float32).max
    ):
        raise ValueError("out_scale must be finite in float32")
    for key, value in state.items():
        if not np.isfinite(value).all():
            raise ValueError(f"nonfinite parameter: {key}")
    if np.any(state["feat_std"] == 0):
        raise ValueError("feat_std must be nonzero")
    if np.any((state["ema_alphas"] < 0) | (state["ema_alphas"] >= 1)):
        raise ValueError("EMA alpha must be in [0, 1), as required by ema_scan")
    if cfg.extra.get("boundary_norm"):
        for index in range(cfg.layers):
            for name in ("weight", "bias"):
                key = f"boundary_norms.{index}.{name}"
                if key not in state or state[key].shape != (cfg.hidden,):
                    raise ValueError(f"invalid boundary normalization parameter: {key}")


def _fold_normalisation(weight, bias, mean, std):
    """Fold only when the float32 coefficient/bias error budget is small.

    Conservative absolute rounding bound for the bias correction; unusually
    large normalization offsets retain the original subtract/divide path.
    """
    scaled = weight.astype(np.float64) / std.astype(np.float64)[None, :]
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
        return weight, bias, False
    return (
        scaled.astype(np.float32),
        (bias.astype(np.float64) - correction).astype(np.float32),
        True,
    )


def _add_model(model, ensemble_weight, config, arrays):
    cfg = ModelConfig.from_json(model.cfg.to_json())
    state = {
        key: tensor.detach().cpu().float().numpy().copy()
        for key, tensor in model.state_dict().items()
    }
    _validate(cfg, state)

    def vector(value):
        index = len(config["vectors"])
        key = f"v{index:04d}"
        config["vectors"].append(key)
        arrays[key] = np.ascontiguousarray(value, dtype=np.float32)
        return index

    def linear(weight, bias):
        index = len(config["matrices"])
        key = f"w{index:04d}"
        config["matrices"].append(key)
        arrays[key] = np.ascontiguousarray(weight.T, dtype=np.float32)
        return index, vector(bias)

    desc = [-1] * 18
    desc[engine.DIFF], desc[engine.NF], desc[engine.DIN] = (
        int(cfg.feat_diff),
        cfg.n_feat,
        cfg.d_in,
    )
    desc[engine.IN_ACT], desc[engine.HEAD_ACT] = (
        ACTIVATIONS[cfg.in_act],
        ACTIVATIONS[cfg.head_act],
    )
    desc[engine.KIND] = int(cfg.rnn == "lstm")
    desc[engine.START], desc[engine.LAYERS] = len(config["layers"]), cfg.layers
    desc[engine.MEAN], desc[engine.STD] = (
        vector(state["feat_mean"]),
        vector(state["feat_std"]),
    )
    desc[engine.ALPHAS] = vector(state["ema_alphas"])
    desc[engine.FOLD] = 0
    width = cfg.n_feat
    first_prefix = "inp" if cfg.d_in else "rnns.0"
    first_w = "weight" if cfg.d_in else "weight_ih_l0"
    first_b = "bias" if cfg.d_in else "bias_ih_l0"
    # An unprojected first-layer residual needs standardized features itself.
    if cfg.d_in or not (cfg.residual and cfg.hidden == cfg.n_feat):
        w, b, folded = _fold_normalisation(
            state[f"{first_prefix}.{first_w}"],
            state[f"{first_prefix}.{first_b}"],
            state["feat_mean"],
            state["feat_std"],
        )
        state[f"{first_prefix}.{first_w}"] = w
        state[f"{first_prefix}.{first_b}"] = b
        desc[engine.FOLD] = int(folded)
    if cfg.d_in:
        desc[engine.PW], desc[engine.PB] = linear(
            state["inp.weight"], state["inp.bias"]
        )
        width = cfg.d_in
    for layer_index in range(cfg.layers):
        prefix = f"rnns.{layer_index}"
        wi, bi = linear(state[f"{prefix}.weight_ih_l0"], state[f"{prefix}.bias_ih_l0"])
        wh, bh = linear(state[f"{prefix}.weight_hh_l0"], state[f"{prefix}.bias_hh_l0"])
        layer = [wi, bi, wh, bh, width, cfg.hidden, int(cfg.residual and width == cfg.hidden)]
        mode = cfg.extra.get("boundary_norm", "")
        if mode:
            config["boundary_norm_version"] = 1
            prefix = f"boundary_norms.{layer_index}"
            layer.extend([1 if mode == "affine" else 2,
                          vector(state[f"{prefix}.weight"]), vector(state[f"{prefix}.bias"])])
        config["layers"].append(layer)
        width = cfg.hidden
    head = "head1" if cfg.head_hidden else "head"
    desc[engine.HW], desc[engine.HB] = linear(
        state[f"{head}.weight"], state[f"{head}.bias"]
    )
    if cfg.head_hidden:
        desc[engine.H2W], desc[engine.H2B] = linear(
            state["head2.weight"], state["head2.bias"]
        )
    config["models"].append(json.loads(cfg.to_json()))
    config["members"].append(desc)
    config["mix"].append([ensemble_weight, cfg.out_scale])
    config["max_hidden"] = max(config["max_hidden"], cfg.hidden)
    config["max_ema"] = max(config["max_ema"], len(cfg.ema_alphas))
    config["workspace_width"] = max(
        config["workspace_width"], cfg.n_feat, cfg.d_in, 4 * cfg.hidden, cfg.head_hidden
    )


def _select_layout(config, arrays):
    size = sum(arrays[key].nbytes for key in config["matrices"])
    config["weight_layout"] = "in_out"
    if (
        size > LAYOUT_THRESHOLD_BYTES
        or config["weights_dtype"] != "fp32"
        or config["gate_layout"] == "fused"
    ):
        config["weight_layout"] = "out_in"
        for key in config["matrices"]:
            arrays[key] = np.ascontiguousarray(arrays[key].T)


def _fuse_gates(config, arrays):
    config["matrix_splits"] = [0] * len(config["matrices"])
    if config["gate_layout"] != "fused":
        return
    for member in config["members"]:
        for index in range(
            member[engine.START], member[engine.START] + member[engine.LAYERS]
        ):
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


def _quantize(config, arrays):
    dtype = config["weights_dtype"]
    config["scales"] = []
    for index, key in enumerate(config["matrices"]):
        w = arrays[key]
        scale_key = None
        if dtype == "bf16":
            bits = w.view(np.uint32)
            # Round to nearest, ties to even; truncation creates a signed bias.
            rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)
            arrays[key] = (rounded >> 16).astype(np.uint16)
            if np.any((arrays[key] & 0x7FFF) == 0x7F80):
                raise ValueError("bf16 weights overflow; use fp32")
        elif dtype == "int8":
            maximum = np.max(np.abs(w), axis=1) if w.size else np.empty(0, np.float32)
            scale = np.maximum(maximum / np.float32(127), np.finfo(np.float32).tiny)
            scale_key = f"s{index:04d}"
            arrays[scale_key] = scale
            arrays[key] = np.clip(np.rint(w / scale[:, None]), -127, 127).astype(
                np.int8
            )
        config["scales"].append(scale_key)


def export_submission(
    models: list[SeqModel],
    weights: list[float],
    out_dir,
    weights_dtype="fp32",
    gate_layout="separate",
    readout=None,
):
    """Write compact/fp32 weights, configuration, runtime and solution.py.

    Existing submission files are refused so exports cannot silently replace a
    trained submission. Models and their train/eval/device state are untouched.
    """
    if not models or len(models) != len(weights):
        raise ValueError("provide one weight for every member of a nonempty ensemble")
    if not np.isfinite(np.asarray(weights, dtype=np.float32)).all():
        raise ValueError("ensemble weights must be finite float32 values")
    if weights_dtype not in ("fp32", "bf16", "int8"):
        raise ValueError("weights_dtype must be fp32, bf16 or int8")
    if gate_layout not in ("separate", "fused"):
        raise ValueError("gate_layout must be separate or fused")
    config = {
        "format_version": 1,
        "weights_dtype": weights_dtype,
        "gate_layout": gate_layout,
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
    arrays = {}
    for model, weight in zip(models, weights):
        _add_model(model, float(weight), config, arrays)
    _select_layout(config, arrays)
    _fuse_gates(config, arrays)
    _quantize(config, arrays)
    directory = Path(out_dir)
    names = ("solution.py", "connectome_engine.py", "config.json", "model.npz", "readout.npz")
    if readout is not None:
        # fitted head from scripts/readout_head.py, applied to the ensemble output
        with np.load(readout) as archive:
            head = {key: np.asarray(archive[key], np.float32) for key in ("xmean", "xstd", "signs", "fmean", "fstd", "coef")}
        if head["coef"].shape != (2, len(head["fmean"]) + 1) or not all(np.isfinite(v).all() for v in head.values()):
            raise ValueError("malformed readout head")
        config["readout"] = "readout.npz"
    for name in names:
        if (directory / name).exists():
            raise FileExistsError(directory / name)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "solution.py").write_text(SOLUTION)
    (directory / "connectome_engine.py").write_text(Path(engine.__file__).read_text())
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    np.savez(directory / "model.npz", **arrays)
    if readout is not None:
        np.savez(directory / "readout.npz", **head)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", action="append", required=True, type=Path)
    parser.add_argument(
        "--weights", nargs="+", type=float, help="defaults to equal weights"
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--weights-dtype", choices=("fp32", "bf16", "int8"), default="fp32"
    )
    parser.add_argument(
        "--gate-layout", choices=("separate", "fused"), default="separate"
    )
    parser.add_argument("--readout", type=Path, help="head .npz from scripts/readout_head.py")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    models = []
    for path in args.ckpt:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = SeqModel(ModelConfig.from_json(checkpoint["config"]))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        models.append(model)
    weights = (
        args.weights if args.weights is not None else [1 / len(models)] * len(models)
    )
    print(
        export_submission(
            models, weights, args.out, args.weights_dtype, args.gate_layout, args.readout
        )
    )


if __name__ == "__main__":
    main()
