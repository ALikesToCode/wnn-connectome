"""Parity against unchanged, whole-chunk torch inference on validation data."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_name] = "1"

import numpy as np
import pytest
import torch

from connectome import export as exporter
from connectome.export import export_submission
from connectome.model import ModelConfig, SeqModel
from tools.pack import pack_submission

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

# These are prediction regression bounds for the seeded models below, not
# universal error bounds on arbitrary recurrent networks. BF16 rounds each
# normal weight within 0.39%; int8 within half a row-scale. The real-checkpoint
# score gate is measured separately by tools/accuracy_check.py.
DTYPE_TOLERANCE = {"fp32": 2e-4, "bf16": 0.008, "int8": 0.02}


@pytest.fixture(scope="session")
def validation():
    path = ROOT / "data/valid/X.npy"
    if not path.exists():
        pytest.skip("validation memmap is not present")
    return np.load(path, mmap_mode="r")


@pytest.fixture
def scratch():
    directory = ROOT / "submissions" / "engine-test-work"
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as path:
        yield Path(path)


def make_model(cfg, seed=5):
    torch.manual_seed(seed)
    model = SeqModel(cfg).eval()
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        model.feat_mean.copy_(
            torch.from_numpy(rng.normal(0.2, 0.4, cfg.n_feat).astype(np.float32))
        )
        model.feat_std.copy_(
            torch.from_numpy(rng.uniform(0.4, 1.8, cfg.n_feat).astype(np.float32))
        )
    return model


def load(directory):
    spec = importlib.util.spec_from_file_location("solution", directory / "solution.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PredictionModel()


def stream(model, rows, seq_ix):
    outputs = np.empty((len(rows), 2), dtype=np.float32)
    first_returned = None
    for step, row in enumerate(rows):
        value = model.predict(
            SimpleNamespace(
                seq_ix=seq_ix, step_in_seq=step, need_prediction=step >= 99, state=row
            )
        )
        if step < 99:
            assert value is None
            outputs[step] = model.engine.output
        else:
            assert value.dtype == np.float32 and value.shape == (2,)
            if first_returned is None:
                first_returned = value
                retained = value.copy()
            outputs[step] = value
    assert np.isfinite(outputs).all()
    if first_returned is not None:
        assert np.array_equal(first_returned, retained), (
            "returned output aliases a reusable buffer"
        )
    return outputs


def reference(model, rows):
    with torch.no_grad():
        return model(torch.from_numpy(rows.copy()).unsqueeze(0))[0][0].numpy()


# Cover every requested option, width-matched residuals at the first and later
# layers, and heterogeneity without an exponential Cartesian product.
VARIANTS = [
    ModelConfig(
        rnn="gru",
        d_in=0,
        hidden=112,
        layers=1,
        feat_diff=False,
        residual=True,
        in_act="none",
    ),
    ModelConfig(
        rnn="lstm",
        d_in=0,
        hidden=64,
        layers=2,
        residual=False,
        ema_alphas=(0.1, 0.01),
        head_hidden=32,
    ),
    ModelConfig(
        rnn="gru",
        d_in=0,
        hidden=64,
        layers=3,
        residual=True,
        ema_alphas=(0.1, 0.01),
        head_hidden=32,
        head_act="tanh",
    ),
    ModelConfig(
        rnn="lstm",
        d_in=0,
        hidden=224,
        layers=1,
        residual=True,
        head_hidden=32,
        head_act="relu",
    ),
    *[
        ModelConfig(
            rnn=kind,
            d_in=96,
            hidden=96,
            layers=layers,
            residual=residual,
            ema_alphas=alphas,
            in_act=activation,
            head_hidden=head,
            head_act=activation,
            out_scale=-1.7,
        )
        for kind, layers, residual, alphas, activation, head in [
            ("gru", 1, False, (), "silu", 0),
            ("lstm", 2, True, (0.1, 0.01), "relu", 32),
            ("gru", 3, True, (0.1, 0.01), "tanh", 32),
            ("lstm", 3, False, (), "none", 0),
            ("gru", 2, False, (0.1, 0.01), "none", 0),
            ("lstm", 1, True, (), "silu", 32),
        ]
    ],
]


@pytest.mark.parametrize(
    "cfg",
    VARIANTS,
    ids=lambda c: f"{c.rnn}-d{c.d_in}-h{c.hidden}-l{c.layers}-{c.in_act}",
)
def test_variants(cfg, validation, scratch, record_property):
    model = make_model(cfg)
    if cfg.in_act == "tanh":
        with torch.no_grad():
            model.feat_std[::2].neg_()
    exported = load(export_submission([model], [1.0], scratch / "variant"))
    signatures = tuple(exported.engine.advance.signatures)
    max_error = 0.0
    for seq in range(2):
        rows = validation[seq, :2000]
        expected = reference(model, rows)
        actual = stream(exported, rows, seq)
        max_error = max(max_error, float(np.max(np.abs(expected - actual))))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-4)
        repeated = stream(exported, rows, seq + 100)
        assert np.array_equal(actual, repeated)
    assert tuple(exported.engine.advance.signatures) == signatures, (
        "real rows triggered JIT compilation"
    )
    record_property("max_abs_error", max_error)
    print(
        f" {cfg.rnn} d={cfg.d_in} h={cfg.hidden} layers={cfg.layers}: max_abs_error={max_error:.9g}"
    )


def test_full_sequence(validation, scratch, record_property):
    cfg = ModelConfig(
        rnn="gru",
        d_in=96,
        hidden=96,
        layers=2,
        residual=True,
        ema_alphas=(0.1, 0.01),
        head_hidden=32,
    )
    model = make_model(cfg, 81)
    directory = export_submission([model], [1.0], scratch / "full")
    rows = validation[0]
    actual = stream(load(directory), rows, 0)
    expected = reference(model, rows)
    error = float(np.max(np.abs(expected - actual)))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-4)
    assert np.array_equal(actual, stream(load(directory), rows, 0))
    record_property("max_abs_error", error)
    print(f" full 20,000-step GRU: max_abs_error={error:.9g}")


@pytest.mark.parametrize("dtype", ["fp32", "bf16", "int8"])
@pytest.mark.parametrize("layout", ["in_out", "out_in"])
def test_fresh_process_determinism(validation, scratch, monkeypatch, layout, dtype):
    monkeypatch.setattr(
        exporter, "LAYOUT_THRESHOLD_BYTES", 0 if layout == "out_in" else 2**60
    )
    model = make_model(ModelConfig(hidden=96, layers=2, ema_alphas=(0.1, 0.01)), 89)
    gates = "fused" if dtype != "fp32" and layout == "out_in" else "separate"
    directory = export_submission([model], [1.0], scratch / "determinism", dtype, gates)
    script = """import importlib.util, sys
from types import SimpleNamespace
import numpy as np
spec = importlib.util.spec_from_file_location("solution", sys.argv[1]+"/solution.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
model = module.PredictionModel()
x = np.load(sys.argv[2], mmap_mode="r")[0]
out = np.empty((len(x), 2), dtype=np.float32)
for i, row in enumerate(x):
    model.predict(SimpleNamespace(seq_ix=0, need_prediction=True, state=row))
    out[i] = model.engine.output
np.save(sys.argv[3], out)
"""
    outputs = []
    for i in range(2):
        output = scratch / f"process-{i}.npy"
        subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(directory),
                str(ROOT / "data/valid/X.npy"),
                str(output),
            ],
            cwd=scratch,
            check=True,
            timeout=180,
        )
        outputs.append(np.load(output))
    assert outputs[0].tobytes() == outputs[1].tobytes()


def test_large_weight_layout(validation, scratch, record_property):
    model = make_model(
        ModelConfig(
            rnn="lstm",
            d_in=256,
            hidden=256,
            layers=2,
            ema_alphas=(0.1, 0.01),
            residual=True,
            head_hidden=32,
        ),
        92,
    )
    exported = load(export_submission([model], [1.0], scratch / "large"))
    assert exported.engine.weight_layout == "out_in"
    error = 0.0
    for seq in range(2):
        rows = validation[seq, :2000]
        actual = stream(exported, rows, seq)
        expected = reference(model, rows)
        error = max(error, float(np.max(np.abs(actual - expected))))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-4)
        assert actual.tobytes() == stream(exported, rows, seq + 100).tobytes()
    record_property("max_abs_error", error)
    print(f" large output-major LSTM: max_abs_error={error:.9g}")


def test_ensemble(validation, scratch, record_property):
    models = [
        make_model(
            ModelConfig(
                d_in=96, hidden=96, layers=2, residual=True, ema_alphas=(0.1, 0.01)
            ),
            12,
        ),
        make_model(
            ModelConfig(
                rnn="lstm", d_in=0, hidden=64, layers=3, head_hidden=32, in_act="tanh"
            ),
            13,
        ),
    ]
    weights = [0.3, 0.7]
    directory = export_submission(models, weights, scratch / "ensemble")
    exported = load(directory)
    error = 0.0
    for seq in range(2):
        rows = validation[seq, :2000]
        expected = sum(
            np.float32(w) * reference(m, rows) for m, w in zip(models, weights)
        )
        actual = stream(exported, rows, seq)
        error = max(error, float(np.max(np.abs(expected - actual))))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-4)
        assert np.array_equal(actual, stream(exported, rows, seq + 100))
    record_property("max_abs_error", error)
    print(f" heterogeneous ensemble: max_abs_error={error:.9g}")


@pytest.mark.parametrize("dtype", ["fp32", "bf16", "int8"])
@pytest.mark.parametrize("backend", ["numpy", "numba-loops"])
@pytest.mark.parametrize("layout", ["in_out", "out_in"])
def test_optional_dependencies(
    validation, scratch, backend, record_property, monkeypatch, layout, dtype
):
    monkeypatch.setattr(
        exporter, "LAYOUT_THRESHOLD_BYTES", 0 if layout == "out_in" else 2**60
    )
    models = [
        make_model(
            ModelConfig(
                rnn=kind,
                d_in=96,
                hidden=32,
                layers=2,
                ema_alphas=(0.1, 0.01),
                head_hidden=32,
            ),
            seed,
        )
        for kind, seed in (("gru", 17), ("lstm", 18))
    ]
    gates = "fused" if dtype != "fp32" and layout == "out_in" else "separate"
    directory = export_submission(
        models, [0.3, 0.7], scratch / "fallback", dtype, gates
    )
    rows = validation[0, :300].copy()
    np.save(scratch / "rows.npy", rows)
    # Block each optional accelerator before importing the exported solution.
    script = """import importlib.util, sys
from types import SimpleNamespace
import numpy as np
sys.modules["numba" if sys.argv[4] == "numpy" else "scipy"] = None
spec = importlib.util.spec_from_file_location("solution", sys.argv[1]+"/solution.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
model = module.PredictionModel()
expected = sys.argv[4]
if expected != "numpy" and model.engine.weights_dtype != "fp32":
    expected = "numba-" + model.engine.weights_dtype
assert model.engine.backend == expected and "torch" not in sys.modules
x = np.load(sys.argv[2])
runs = []
for seq in (0, 1):
    result = []
    for i, row in enumerate(x):
        model.predict(SimpleNamespace(seq_ix=seq, need_prediction=i>=99, state=row))
        result.append(model.engine.output.copy())
    runs.append(np.array(result))
assert np.array_equal(*runs)
np.save(sys.argv[3], runs[0])
"""
    subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(directory),
            str(scratch / "rows.npy"),
            str(scratch / "out.npy"),
            backend,
        ],
        cwd=scratch,
        check=True,
        timeout=120,
    )
    expected = sum(
        np.float32(w) * reference(m, rows) for m, w in zip(models, (0.3, 0.7))
    )
    actual = np.load(scratch / "out.npy")
    error = float(np.max(np.abs(actual - expected)))
    record_property("max_abs_error", error)
    print(f" {backend}: max_abs_error={error:.9g}")
    np.testing.assert_allclose(actual, expected, rtol=0, atol=DTYPE_TOLERANCE[dtype])


@pytest.mark.parametrize("dtype", ["fp32", "bf16", "int8"])
def test_pack_and_cli(validation, scratch, monkeypatch, dtype):
    model = make_model(ModelConfig(hidden=32, layers=1), 99)
    checkpoint = scratch / "checkpoint.pt"
    torch.save(
        {"config": model.cfg.to_json(), "state_dict": model.state_dict()}, checkpoint
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "connectome.export",
            "--ckpt",
            str(checkpoint),
            "--out",
            str(scratch / "cli"),
            "--weights-dtype",
            dtype,
            "--gate-layout",
            "separate" if dtype == "fp32" else "fused",
        ],
        cwd=ROOT,
        check=True,
        timeout=120,
    )
    assert (
        json.loads((scratch / "cli/config.json").read_text())["weights_dtype"] == dtype
    )
    archive = pack_submission(
        scratch / "cli", scratch / "packed.zip", ROOT / "data/valid/X.npy"
    )
    assert archive.stat().st_size < 20_000_000
    import tools.pack as packing

    monkeypatch.setattr(packing, "LIMIT_BYTES", 10)
    with pytest.raises(ValueError, match="must be below"):
        pack_submission(
            scratch / "cli", scratch / "too-big.zip", ROOT / "data/valid/X.npy"
        )
    assert not (scratch / "too-big.zip").exists()
    with pytest.raises(FileExistsError):
        export_submission([model], [1.0], scratch / "cli")


def test_export_validation_and_folding(scratch):
    model = make_model(
        ModelConfig(d_in=0, hidden=112, layers=1, feat_diff=False, residual=True)
    )
    directory = export_submission([model], [1.0], scratch / "residual")
    assert json.loads((directory / "config.json").read_text())["members"][0][-1] == 0
    with pytest.raises(ValueError, match="weights_dtype"):
        export_submission([model], [1.0], scratch / "bad-dtype", "fp16")
    with pytest.raises(ValueError, match="one weight"):
        export_submission([model], [], scratch / "bad-length")
    with pytest.raises(ValueError, match="finite"):
        export_submission([model], [float("nan")], scratch / "bad-weight")
    with torch.no_grad():
        model.feat_std[0] = 0
    with pytest.raises(ValueError, match="nonzero"):
        export_submission([model], [1.0], scratch / "bad-std")
    tiny_std = make_model(ModelConfig(hidden=32, layers=1))
    with torch.no_grad():
        tiny_std.feat_mean.zero_()
        tiny_std.feat_std[0] = 1e-40
    directory = export_submission([tiny_std], [1.0], scratch / "unfoldable")
    assert json.loads((directory / "config.json").read_text())["members"][0][-1] == 0


@pytest.mark.parametrize("gate_layout", ["separate", "fused"])
@pytest.mark.parametrize("dtype", ["fp32", "bf16", "int8"])
@pytest.mark.parametrize("kind", ["gru", "lstm"])
def test_compact_parity(validation, scratch, record_property, dtype, kind, gate_layout):
    cfg = ModelConfig(
        rnn=kind,
        d_in=0 if kind == "gru" else 96,
        hidden=112 if kind == "gru" else 96,
        layers=2,
        residual=True,
        feat_diff=kind != "gru",
        ema_alphas=() if kind == "gru" else (0.1, 0.01),
        head_hidden=32,
        head_act="tanh",
        out_scale=-1.7,
    )
    model = make_model(cfg, 111)
    directory = export_submission(
        [model], [1.0], scratch / "compact", dtype, gate_layout
    )
    exported = load(directory)
    error = 0.0
    for seq in range(2):
        rows = validation[seq, :2000]
        actual = stream(exported, rows, seq)
        expected = reference(model, rows)
        error = max(error, float(np.max(np.abs(actual - expected))))
        np.testing.assert_allclose(
            actual, expected, atol=DTYPE_TOLERANCE[dtype], rtol=0
        )
        assert np.array_equal(actual, stream(exported, rows, seq + 100))
    with np.load(directory / "model.npz", allow_pickle=False) as arrays:
        config = json.loads((directory / "config.json").read_text())
        storage = {"fp32": np.float32, "bf16": np.uint16, "int8": np.int8}[dtype]
        assert all(arrays[key].dtype == storage for key in config["matrices"])
        assert all(arrays[key].dtype == np.float32 for key in config["vectors"])
    assert exported.engine.output.dtype == np.float32
    record_property("max_abs_error", error)
    print(f" {kind}/{dtype}: max_abs_error={error:.9g}")


def test_compact_rounding_and_zero_rows(scratch):
    for dtype in ("bf16", "int8"):
        model = make_model(ModelConfig(hidden=8, d_in=8, layers=1), 112)
        with torch.no_grad():
            model.head.weight.zero_()
        directory = export_submission([model], [1.0], scratch / dtype, dtype)
        exported = load(directory)
        row = np.zeros(112, np.float32)
        exported.engine.advance(row, True, *exported.engine.args)
        np.testing.assert_allclose(
            exported.engine.output, model.head.bias.detach().numpy(), atol=1e-7
        )
    config = {"weights_dtype": "bf16", "matrices": ["w"]}
    # Exactly halfway rounds to the even retained mantissa, on either side.
    original = np.array([0x3F808000, 0x3F818000, 0xBF808000], np.uint32)
    arrays = {"w": original.view(np.float32).reshape(1, -1)}
    exporter._quantize(config, arrays)
    np.testing.assert_array_equal(arrays["w"][0], [0x3F80, 0x3F82, 0xBF80])


def test_accuracy_mask_convention(scratch, monkeypatch):
    from tools import accuracy_check

    rng = np.random.default_rng(2)
    y = rng.normal(size=(1, 20_000, 2)).astype(np.float32)
    mask = np.ones((1, 20_000), bool)
    mask[:, 100:200] = False
    for name, value in (
        ("X", np.zeros((1, 20_000, 112), np.float32)),
        ("Y", y),
        ("M", mask),
    ):
        np.save(scratch / f"{name}.npy", value)
    baseline, candidate = y.copy(), y.copy()
    candidate[:, :99] += 100
    candidate[:, 100:200] -= 100
    for dtype in ("fp32", "bf16"):
        directory = scratch / dtype
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps({"weights_dtype": dtype}))
    monkeypatch.setattr(
        accuracy_check,
        "predict",
        lambda directory, *_: baseline if directory.name == "fp32" else candidate,
    )
    report = accuracy_check.check(scratch / "fp32", [scratch / "bf16"], scratch, 1)[1]
    assert report["score_delta"] == 0
    assert report["max_abs_difference"] >= 100
    assert report["max_abs_difference_scored"] == 0
    assert report["scored_rows"] == 20_000 - 99 - 100


def test_readout_head(validation, scratch):
    from connectome.readout import Head, book_summaries, design

    cfg = ModelConfig(rnn="lstm", d_in=64, hidden=64, layers=1, ema_alphas=(0.1,))
    model = make_model(cfg, 17)
    rows = np.array(validation[3][:3000])
    p = reference(model, rows)
    rng = np.random.default_rng(3)
    x = torch.from_numpy(rows)
    xmean, xstd = x.mean(0), x.std(0) + 0.1
    signs = torch.from_numpy(rng.choice([-1.0, 1.0], 112).astype(np.float32))
    f = design(torch.from_numpy(p), book_summaries(x, xmean, xstd, signs))
    arrays = dict(xmean=xmean.numpy(), xstd=xstd.numpy(), signs=signs.numpy(), fmean=f.mean(0).numpy(),
                  fstd=(f.std(0) + 1e-3).numpy(),
                  coef=(0.02 * rng.standard_normal((2, f.shape[1] + 1))).astype(np.float32))
    np.savez(scratch / "head.npz", **arrays)
    directory = export_submission([model], [1.0], scratch / "readout", readout=scratch / "head.npz")
    actual = stream(load(directory), rows, 0)[99:]
    expected = Head(arrays)(torch.from_numpy(p), x).numpy()[99:]
    assert np.abs(expected - p[99:]).max() > 0.01  # the head changes the output
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-4)
