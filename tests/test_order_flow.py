import math
import sys

import pytest
import torch

from connectome.export import export_submission
from connectome.model import ModelConfig, SeqModel
from connectome.order_flow import N_FLOW, ordinal_order_flow
from connectome.train import main


@pytest.mark.parametrize("off", [0, 52])
@pytest.mark.parametrize("side", [0, 11])
@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_queue_cases_and_instrument_depth_layout(off, side, direction):
    x, prev = torch.zeros(1, 1, 112), torch.zeros(1, 112)
    level = 7
    x[..., off + side + level] = direction
    x[..., off + side + 22 + level] = math.log(0.8 / 0.2)
    prev[..., off + side + 22 + level] = math.log(0.3 / 0.7)
    if side == 0:
        want = {-1: -0.3, 0: 0.5, 1: 0.8}[direction]
    else:
        want = {-1: -0.8, 0: -0.5, 1: 0.3}[direction]
    expected = torch.zeros(1, 1, N_FLOW)
    expected[..., (11 if off else 0) + level] = want
    torch.testing.assert_close(ordinal_order_flow(x, prev), expected)


def test_independent_four_term_reference():
    rng = torch.Generator().manual_seed(71)
    x = torch.randn(2, 31, 112, generator=rng, dtype=torch.float64)
    prev = torch.randn(2, 112, generator=rng, dtype=torch.float64)
    for off in (0, 52):
        x[:, 1::2, off:off + 22] = x[:, ::2, off:off + 22][:, :15]
    want = torch.zeros(2, 31, N_FLOW, dtype=torch.float64)

    def q(z):
        return 1 / (1 + math.exp(-float(z)))

    for b in range(2):
        for t in range(31):
            old = prev[b] if t == 0 else x[b, t - 1]
            for instrument, off in enumerate((0, 52)):
                for level in range(11):
                    bp, ap = off + level, off + 11 + level
                    bv, av = off + 22 + level, off + 33 + level
                    want[b, t, instrument * 11 + level] = (
                        int(x[b, t, bp] >= old[bp]) * q(x[b, t, bv])
                        - int(x[b, t, bp] <= old[bp]) * q(old[bv])
                        - int(x[b, t, ap] <= old[ap]) * q(x[b, t, av])
                        + int(x[b, t, ap] >= old[ap]) * q(old[av]))
    torch.testing.assert_close(ordinal_order_flow(x, prev), want, atol=1e-14, rtol=1e-14)


def test_prefix_chunks_reset_and_irrelevant_columns():
    rng = torch.Generator().manual_seed(72)
    x = torch.randn(2, 73, 112, generator=rng)
    full = ordinal_order_flow(x, x[:, 0])
    torch.testing.assert_close(full[:, 0], torch.zeros(2, N_FLOW))
    chunks, previous = [], x[:, 0]
    for start, stop in ((0, 1), (1, 19), (19, 61), (61, 73)):
        chunks.append(ordinal_order_flow(x[:, start:stop], previous))
        previous = x[:, stop - 1]
    torch.testing.assert_close(torch.cat(chunks, 1), full, atol=0, rtol=0)
    changed = x.clone()
    changed[:, 37:] = torch.randn(2, 36, 112, generator=rng)
    torch.testing.assert_close(ordinal_order_flow(changed, changed[:, 0])[:, :37], full[:, :37], atol=0, rtol=0)
    for a, b in ((44, 52), (96, 112)):
        changed = x.clone()
        changed[..., a:b] = torch.randn(changed[..., a:b].shape, generator=rng) * 100
        torch.testing.assert_close(ordinal_order_flow(changed, changed[:, 0]), full, atol=0, rtol=0)
    torch.testing.assert_close(ordinal_order_flow(x, x[:, 0]), full, atol=0, rtol=0)


def test_price_order_invariance_and_clipping_negative_control():
    rng = torch.Generator().manual_seed(73)
    x = torch.randn(2, 40, 112, generator=rng, dtype=torch.float64)
    shifted = x.clone()
    for off in (0, 52):
        scale = torch.linspace(1, 3, 22, dtype=x.dtype)
        shift = torch.linspace(-2, 2, 22, dtype=x.dtype)
        shifted[..., off:off + 22] = x[..., off:off + 22] * scale + shift
    torch.testing.assert_close(ordinal_order_flow(x, x[:, 0]), ordinal_order_flow(shifted, shifted[:, 0]))
    raw = torch.zeros(1, 2, 112)
    raw[:, 0, 0], raw[:, 1, 0] = 3, 4
    clipped = raw.clamp(-2.35, 2.35)
    assert ordinal_order_flow(raw, raw[:, 0])[0, 1, 0] == 0.5
    assert ordinal_order_flow(clipped, clipped[:, 0])[0, 1, 0] == 0


def test_mirrored_book_reverses_pressure():
    rng = torch.Generator().manual_seed(74)
    x = torch.randn(2, 40, 112, generator=rng, dtype=torch.float64)
    mirror = x.clone()
    for off in (0, 52):
        mirror[..., off:off + 11] = -x[..., off + 11:off + 22]
        mirror[..., off + 11:off + 22] = -x[..., off:off + 11]
        mirror[..., off + 22:off + 33] = x[..., off + 33:off + 44]
        mirror[..., off + 33:off + 44] = x[..., off + 22:off + 33]
    torch.testing.assert_close(ordinal_order_flow(mirror, mirror[:, 0]), -ordinal_order_flow(x, x[:, 0]))


def test_volume_gradients_and_finite_extremes():
    x = torch.zeros(2, 5, 112, requires_grad=True)
    prev = torch.zeros(2, 112)
    result = ordinal_order_flow(x, prev)
    result.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert (x.grad[:, -1, 22:33] > 0).all()
    assert (x.grad[:, -1, 33:44] < 0).all()
    extreme = torch.randn(2, 30, 112) * 10000
    out = ordinal_order_flow(extreme, extreme[:, 0])
    assert torch.isfinite(out).all() and (out.abs() <= 2).all()


@pytest.mark.parametrize("shape,previous", [((2, 0, 112), (2, 112)), ((2, 3, 111), (2, 111)),
                                            ((3, 112), (112,)), ((2, 3, 112), (3, 112))])
def test_invalid_layout(shape, previous):
    with pytest.raises(ValueError):
        ordinal_order_flow(torch.zeros(shape), torch.zeros(previous))


@pytest.mark.parametrize("rnn", ["gru", "lstm"])
def test_flow_model_features_gradients_prefix_chunks_and_rows(rnn):
    torch.manual_seed(75)
    cfg = ModelConfig(hidden=8, d_in=8, layers=2, rnn=rnn, extra={"fe_ofi": True})
    model = SeqModel(cfg).eval()
    x = torch.randn(2, 59, 112)
    f, _ = model.features(x, model.init_feat_state(x[:, 0]))
    assert cfg.n_feat == 246 and f.shape == (2, 59, 246)
    torch.testing.assert_close(f[..., -N_FLOW:], ordinal_order_flow(x, x[:, 0]))
    with torch.no_grad():
        full = model(x)[0]
        changed = x.clone()
        changed[:, 29:] = torch.randn_like(changed[:, 29:])
        torch.testing.assert_close(model(changed)[0][:, :29], full[:, :29], atol=1e-6, rtol=1e-6)
        chunks, state = [], None
        for start, stop in ((0, 1), (1, 17), (17, 59)):
            out, state = model(x[:, start:stop], state)
            chunks.append(out)
        torch.testing.assert_close(torch.cat(chunks, 1), full, atol=1e-6, rtol=1e-6)
        rows, state = [], None
        for t in range(x.shape[1]):
            out, state = model(x[:, t:t+1], state)
            rows.append(out)
        torch.testing.assert_close(torch.cat(rows, 1), full, atol=1e-6, rtol=1e-6)
    model.train()
    model(x)[0].square().mean().backward()
    grad = model.inp.weight.grad[:, -N_FLOW:]
    assert torch.isfinite(grad).all() and (grad.abs().sum(0) > 0).all()


def test_flow_feature_composition_and_no_diff_projection():
    x = torch.randn(2, 25, 112)
    cfg = ModelConfig(hidden=8, d_in=8, ema_alphas=(0.1,), extra={
        "fe_ofi": True, "events": True, "anchor": True, "fe_xs": True,
        "fe_vol": True, "fe_evd": True, "fe_ext": True})
    model = SeqModel(cfg)
    f, _ = model.features(x, model.init_feat_state(x[:, 0]))
    assert f.shape[-1] == cfg.n_feat
    torch.testing.assert_close(f[..., -N_FLOW:], ordinal_order_flow(x, x[:, 0]))
    assert torch.isfinite(model(x)[0]).all()
    raw = SeqModel(ModelConfig(hidden=8, d_in=0, feat_diff=False, extra={"fe_ofi": True}))
    assert raw.cfg.n_feat == 134 and raw(x)[0].shape == (2, 25, 2)


@pytest.mark.parametrize("rnn", ["gru", "lstm"])
def test_disabled_flow_preserves_legacy_weights_and_output(rnn):
    torch.manual_seed(76)
    original = SeqModel(ModelConfig(hidden=8, d_in=8, rnn=rnn)).eval()
    torch.manual_seed(76)
    disabled = SeqModel(ModelConfig(hidden=8, d_in=8, rnn=rnn, extra={"fe_ofi": False})).eval()
    disabled.load_state_dict(original.state_dict(), strict=True)
    x = torch.randn(2, 23, 112)
    torch.testing.assert_close(original(x)[0], disabled(x)[0], atol=0, rtol=0)


def test_flow_checkpoint_roundtrip_and_export_guard(tmp_path):
    model = SeqModel(ModelConfig(hidden=8, d_in=8, extra={"fe_ofi": True})).eval()
    path = tmp_path / "flow.pt"
    torch.save({"config": model.cfg.to_json(), "state_dict": model.state_dict()}, path)
    ck = torch.load(path, weights_only=False)
    restored = SeqModel(ModelConfig.from_json(ck["config"])).eval()
    restored.load_state_dict(ck["state_dict"], strict=True)
    x = torch.randn(2, 23, 112)
    torch.testing.assert_close(restored(x)[0], model(x)[0], atol=0, rtol=0)
    with pytest.raises(ValueError, match="fe_ofi"):
        export_submission([restored], [1.0], tmp_path / "export")
    assert not (tmp_path / "export").exists()


@pytest.mark.parametrize("columns", [[0], [104]])
def test_flow_cannot_bypass_raw_column_mask(columns):
    with pytest.raises(ValueError, match="drop_cols"):
        SeqModel(ModelConfig(extra={"fe_ofi": True, "drop_cols": columns}))


def test_flow_invalid_cli_fails_before_cuda_or_output(monkeypatch, tmp_path):
    out = tmp_path / "never-created"
    monkeypatch.setattr(sys, "argv", ["train", "--name", str(out), "--fe-ofi", "--drop-cols", "0"])
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2 and not out.exists()
