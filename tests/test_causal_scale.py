"""Causal scale branches preserve raw-path initialization and streaming state."""
import copy
import sys

import pytest
import torch

from connectome.causal_scale import CausalScale, load_scale_warmstart
from connectome.export import export_submission
from connectome.model import XS_GROUPS, ModelConfig, SeqModel, ema_scan
from connectome.train import detach, main
from tests import train_harness as harness


def make_model(kind="", dtype=torch.float64):
    return SeqModel(ModelConfig(hidden=8, extra={"causal_scale": kind} if kind else {})).to(dtype)


def set_normalization(model):
    with torch.no_grad():
        model.feat_mean.copy_(torch.linspace(-2, 3, model.cfg.n_feat))
        model.feat_std.copy_(torch.linspace(.5, 2, model.cfg.n_feat))


def assert_state_close(got, want, atol=1e-12, rtol=1e-11):
    assert len(got[0]) == len(want[0]) and len(got[1]) == len(want[1])
    for left, right in zip((*got[0], *got[1]), (*want[0], *want[1])):
        torch.testing.assert_close(left, right, atol=atol, rtol=rtol)


def literal_features(current, kind):
    mean, energy, rows = current[:, 0].double(), current.new_ones(len(current), 13).double(), []
    for row in current.double().unbind(1):
        mean = .99 * mean + .01 * row
        innovation = row - mean
        squared = torch.stack([innovation[:, a:b].square().mean(-1) for a, b in XS_GROUPS], -1)
        energy = .99 * energy + .01 * squared
        scale = (.5 + .5 * energy).sqrt()
        values = innovation
        if kind == "normalized":
            values = torch.cat([innovation[:, a:b] / scale[:, k:k + 1]
                                for k, (a, b) in enumerate(XS_GROUPS)], -1)
        rows.append(torch.cat([values, scale.log()], -1))
    return torch.stack(rows, 1).to(current.dtype), (mean, energy)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_modes_preserve_base_parameters_rng_buffers_predictions_and_budget(dtype):
    models, rngs = [], []
    for kind in ("", "normalized", "unscaled"):
        torch.manual_seed(621)
        candidate = make_model(kind, dtype)
        set_normalization(candidate)
        models.append(candidate)
        rngs.append(torch.get_rng_state())
    x = torch.randn(2, 41, 112, dtype=dtype)
    plain, normalized, unscaled = models
    with torch.no_grad():
        expected, plain_state = plain(x)
        for candidate, rng in zip(models[1:], rngs[1:]):
            assert torch.equal(rng, rngs[0])
            assert candidate.cfg.n_feat == plain.cfg.n_feat == 224
            assert dict(candidate.named_buffers()).keys() == dict(plain.named_buffers()).keys()
            for key, value in plain.state_dict().items():
                assert torch.equal(candidate.state_dict()[key], value)
            actual, state = candidate(x)
            assert torch.equal(actual, expected)
            assert_state_close((state[0][:2], state[1]), plain_state, atol=0, rtol=0)
            assert state[0][-2].shape == (2, 112) and state[0][-1].shape == (2, 13)
            assert all(t.dtype == torch.float64 for t in state[0][-2:])
            assert sum(p.numel() for p in candidate.parameters()) - sum(p.numel() for p in plain.parameters()) == 16128
    for key, value in normalized.state_dict().items():
        assert torch.equal(unscaled.state_dict()[key], value)


@pytest.mark.parametrize("kind", ["normalized", "unscaled"])
def test_features_match_literal_updated_mean_energy_and_full_history(kind):
    torch.manual_seed(622)
    current = torch.randn(2, 601, 112, dtype=torch.float64)
    branch = CausalScale(kind, XS_GROUPS).double()
    actual, state = branch.features(current, None, ema_scan)
    expected, reference = literal_features(current, kind)
    torch.testing.assert_close(actual, expected, atol=2e-13, rtol=2e-12)
    for got, want in zip(state, reference):
        torch.testing.assert_close(got, want, atol=2e-13, rtol=2e-12)
    # Row zero has zero innovation and the already-updated energy .99.
    torch.testing.assert_close(actual[:, 0, :112], torch.zeros_like(actual[:, 0, :112]), atol=1e-15, rtol=0)
    torch.testing.assert_close(actual[:, 0, 112:], torch.full_like(actual[:, 0, 112:], .995 ** .5).log())


@pytest.mark.parametrize("kind", ["normalized", "unscaled"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_learned_branch_matches_whole_chunks_rows_and_resets(kind, dtype):
    torch.manual_seed(623)
    model = make_model(kind, dtype).eval()
    set_normalization(model)
    with torch.no_grad():
        model.causal_scale.projection.weight.normal_(0, .03)
        model.causal_scale.projection.bias.normal_(0, .03)
    x = torch.randn(2, 521, 112, dtype=dtype)
    atol, rtol = (2e-6, 2e-5) if dtype == torch.float32 else (1e-12, 1e-11)
    before = copy.deepcopy(model.state_dict())
    with torch.no_grad():
        full, final = model(x)
        for chunk in (1, 97, 256):
            state, outputs = None, []
            for start in range(0, x.shape[1], chunk):
                out, state = model(x[:, start:start + chunk], state)
                outputs.append(out)
                state = detach(state)
            torch.testing.assert_close(torch.cat(outputs, 1), full, atol=atol, rtol=rtol)
            assert_state_close(state, final, atol, rtol)
        # A fresh sequence never reuses the previous call's feature or recurrent state.
        model(x + 100)
        reset, reset_state = model(x)
        assert torch.equal(reset, full)
        assert_state_close(reset_state, final, 0, 0)
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in before.items())


@pytest.mark.parametrize("kind", ["normalized", "unscaled"])
def test_future_and_other_sequences_do_not_change_predictions(kind):
    torch.manual_seed(624)
    model = make_model(kind)
    with torch.no_grad():
        model.causal_scale.projection.weight.normal_(0, .03)
        x = torch.randn(2, 337, 112, dtype=torch.float64)
        full = model(x)[0]
        changed = x.clone()
        changed[:, 172:] += 100
        assert torch.equal(model(changed)[0][:, :172], full[:, :172])
        changed = x.clone()
        changed[1] *= 100
        assert torch.equal(model(changed)[0][0], full[0])


@pytest.mark.parametrize("kind", ["normalized", "unscaled"])
def test_branch_uses_normalized_current_values_and_preserves_canonical_features(kind):
    torch.manual_seed(625)
    model = make_model(kind)
    set_normalization(model)
    x = torch.randn(2, 17, 112, dtype=torch.float64)
    captured = []
    handle = model.causal_scale.register_forward_pre_hook(lambda _, args: captured.append(args[0].clone()))
    with torch.no_grad():
        model(x)
    handle.remove()
    assert torch.equal(captured[0], (x - model.feat_mean[:112]) / model.feat_std[:112])
    plain = make_model()
    expected, expected_state = plain.features(x, plain.init_feat_state(x[:, 0]))
    actual, actual_state = model.features(x, model.init_feat_state(x[:, 0]))
    assert torch.equal(actual, expected)
    assert all(torch.equal(got, want) for got, want in zip(actual_state, expected_state))


@pytest.mark.parametrize("kind", ["normalized", "unscaled"])
def test_checkpoint_and_explicit_stream_state_roundtrip(tmp_path, kind):
    torch.manual_seed(626)
    model = make_model(kind)
    x = torch.randn(2, 63, 112, dtype=torch.float64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    optimizer.zero_grad()
    (model(x)[0] - .7).square().mean().backward()
    assert all(p.grad.abs().sum() > 0 for p in model.causal_scale.parameters())
    optimizer.step()
    assert model.causal_scale.projection.weight.abs().sum() > 0
    with torch.no_grad():
        _, state = model(x[:, :31])
        expected, final = model(x[:, 31:], state)
    path = tmp_path / "stream.pt"
    torch.save({"config": model.cfg.to_json(), "state_dict": model.state_dict(), "stream_state": detach(state)}, path)
    checkpoint = torch.load(path, weights_only=True)
    restored = SeqModel(ModelConfig.from_json(checkpoint["config"])).double()
    restored.load_state_dict(checkpoint["state_dict"], strict=True)
    with torch.no_grad():
        actual, actual_state = restored(x[:, 31:], checkpoint["stream_state"])
    assert torch.equal(actual, expected)
    assert_state_close(actual_state, final, 0, 0)


def test_only_scale_division_differs_between_modes():
    torch.manual_seed(627)
    x = torch.randn(2, 79, 112, dtype=torch.float64) * 3
    normalized = CausalScale("normalized", XS_GROUPS).double()
    unscaled = CausalScale("unscaled", XS_GROUPS).double()
    fn, sn = normalized.features(x, None, ema_scan)
    fu, su = unscaled.features(x, None, ema_scan)
    assert torch.equal(fn[..., 112:], fu[..., 112:])
    assert all(torch.equal(left, right) for left, right in zip(sn, su))
    for k, (a, b) in enumerate(XS_GROUPS):
        torch.testing.assert_close(fn[..., a:b] * fu[..., 112 + k:113 + k].exp(), fu[..., a:b])
    assert not torch.equal(fn[..., :112], fu[..., :112])


@pytest.mark.parametrize("kind", ["normalized", "unscaled"])
def test_plain_warmstart_preserves_every_base_tensor_and_zeros_only_branch(kind):
    torch.manual_seed(628)
    plain = make_model()
    set_normalization(plain)
    candidate = make_model(kind)
    with torch.no_grad():
        candidate.causal_scale.projection.weight.fill_(4)
        candidate.causal_scale.projection.bias.fill_(5)
    load_scale_warmstart(candidate, plain.state_dict(), plain.cfg.to_json())
    for key, value in plain.state_dict().items():
        assert torch.equal(candidate.state_dict()[key], value)
    assert all(torch.count_nonzero(p) == 0 for p in candidate.causal_scale.parameters())
    x = torch.randn(2, 31, 112, dtype=torch.float64)
    assert torch.equal(candidate(x)[0], plain(x)[0])
    with torch.no_grad():
        candidate.causal_scale.projection.weight.fill_(.01)
    restored = make_model(kind)
    load_scale_warmstart(restored, candidate.state_dict(), candidate.cfg.to_json())
    assert torch.equal(restored(x)[0], candidate(x)[0])


@pytest.mark.parametrize("source_kind,target_kind", [("unscaled", "normalized"), ("normalized", "unscaled")])
def test_warmstart_rejects_cross_mode_learned_checkpoint_before_mutation(source_kind, target_kind):
    source, target = make_model(source_kind), make_model(target_kind)
    with torch.no_grad():
        source.causal_scale.projection.weight.fill_(.2)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(RuntimeError, match="causal_scale initializer mode"):
        load_scale_warmstart(target, source.state_dict(), source.cfg.to_json())
    assert all(torch.equal(value, target.state_dict()[key]) for key, value in before.items())


@pytest.mark.parametrize("fault", ["missing_config", "missing_branch", "bad_json", "bad_config"])
def test_warmstart_requires_consistent_branch_metadata(fault):
    source, target = make_model("normalized"), make_model("normalized")
    state, config = source.state_dict(), source.cfg.to_json()
    if fault == "missing_config":
        config = None
    elif fault == "missing_branch":
        state = make_model().state_dict()
    elif fault == "bad_json":
        config = "{"
    else:
        config = {"extra": None}
    before = copy.deepcopy(target.state_dict())
    error = TypeError if fault in ("missing_config", "bad_config") else RuntimeError
    with pytest.raises(error, match="causal_scale initializer"):
        load_scale_warmstart(target, state, config)
    assert all(torch.equal(value, target.state_dict()[key]) for key, value in before.items())


@pytest.mark.parametrize("change", [
    {"in_act": "tanh"}, {"out_scale": 2.0}, {"feat_diff": False}, {"ema_alphas": (.01,)},
    {"rnn": "lstm"}, {"residual": True}, {"extra": {"dropout": .1}},
])
def test_warmstart_rejects_changed_base_semantics_before_mutation(change):
    plain, target = make_model(), make_model("normalized")
    before = copy.deepcopy(target.state_dict())
    source_config = ModelConfig(hidden=8, **change).to_json()
    with pytest.raises(RuntimeError, match="causal_scale initializer config: base semantics differ"):
        load_scale_warmstart(target, plain.state_dict(), source_config)
    assert all(torch.equal(value, target.state_dict()[key]) for key, value in before.items())


def test_warmstart_accepts_equivalent_inactive_config_values():
    plain, target = make_model(), make_model("normalized")
    config = ModelConfig(hidden=8, head_act="tanh", extra={"dropout": 0.0}).to_json()
    load_scale_warmstart(target, plain.state_dict(), config)
    assert all(torch.equal(value, target.state_dict()[key]) for key, value in plain.state_dict().items())


@pytest.mark.parametrize("fault", ["base_missing", "unexpected", "partial_branch", "wrong_shape"])
def test_warmstart_rejects_bad_keys_or_shape_before_mutation(fault):
    candidate = make_model("normalized")
    before = copy.deepcopy(candidate.state_dict())
    plain = make_model()
    state = copy.deepcopy(plain.state_dict())
    if fault == "base_missing":
        state.pop("feat_mean")
    elif fault == "unexpected":
        state["lattice_heads.0.weight"] = torch.ones(1)
    elif fault == "partial_branch":
        state["causal_scale.projection.bias"] = torch.zeros(128)
    else:
        state["inp.weight"] = state["inp.weight"][:, :-1]
    with pytest.raises(RuntimeError, match="causal_scale initializer"):
        load_scale_warmstart(candidate, state, plain.cfg.to_json())
    assert all(torch.equal(value, candidate.state_dict()[key]) for key, value in before.items())


@pytest.mark.parametrize("overrides,extra", [
    ({}, {"causal_scale": "future"}), ({"rnn": "lstm"}, {}), ({"d_in": 0}, {}),
    ({"d_in": 64}, {}), ({"in_act": "relu"}, {}), ({"feat_diff": False}, {}),
    ({"ema_alphas": (.01,)}, {}), ({"head_hidden": 8}, {}), ({"residual": True}, {}),
    ({}, {"drop_cols": [0]}), ({}, {"in_mlp": 8}), ({}, {"book_encoder": True}),
    ({}, {"fe_vol": True}), ({}, {"dropout": .1}), ({}, {"aux": 1}),
    ({}, {"input_interaction": "bilinear", "interaction_rank": 4}),
])
def test_invalid_configurations_fail_early(overrides, extra):
    with pytest.raises(ValueError, match="causal_scale"):
        ModelConfig(**overrides, extra={"causal_scale": "normalized", **extra})


@pytest.mark.parametrize("fault", ["missing", "shape", "dtype"])
def test_missing_or_malformed_carried_statistics_are_rejected(fault):
    model = make_model("normalized")
    x = torch.randn(2, 5, 112, dtype=torch.float64)
    _, state = model(x)
    fs, hs = state
    if fault == "missing":
        fs = fs[:2]
    elif fault == "shape":
        fs = (*fs[:3], fs[-1][:, :-1])
    else:
        fs = (*fs[:3], fs[-1].float())
    with pytest.raises(ValueError, match="causal_scale"):
        model(x, (fs, hs))


@pytest.mark.parametrize("kind", ["normalized", "unscaled"])
def test_export_rejects_branch_before_writing_files(tmp_path, kind):
    target = tmp_path / "submission"
    with pytest.raises(ValueError, match="causal_scale"):
        export_submission([make_model(kind)], [1.], target)
    assert not target.exists()


@pytest.mark.parametrize("flags", [("--d-in", "8"), ("--rnn", "lstm"), ("--fe-vol",), ("--amp", "bf16")])
def test_invalid_cli_fails_before_gpu_or_files(tmp_path, monkeypatch, flags):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda _: pytest.fail("touched CUDA"))
    monkeypatch.setattr(sys, "argv", ["train", "--name", "invalid", "--causal-scale", "normalized",
                                      "--mem-frac", ".1", *flags])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and not list(tmp_path.iterdir())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("kind", ["normalized", "unscaled"])
def test_cuda_synthetic_training_warmstarts_and_reloads(tmp_path, monkeypatch, kind):
    root = harness.synthetic_root(tmp_path)
    base = make_model(dtype=torch.float32)
    set_normalization(base)
    init = tmp_path / "plain.pt"
    torch.save({"config": base.cfg.to_json(), "state_dict": base.state_dict()}, init)
    records, checkpoint = harness.run(monkeypatch, root, tmp_path / "runs", kind,
                                      "--d-in", "128", "--causal-scale", kind, "--init", str(init),
                                      "--mem-frac", ".1")
    assert len(records) == 2
    restored = SeqModel(ModelConfig.from_json(checkpoint["config"]))
    restored.load_state_dict(checkpoint["state_dict"], strict=True)
    assert restored.cfg.extra["causal_scale"] == kind
    assert restored.causal_scale.projection.weight.abs().sum() > 0
    for key, value in base.named_buffers():
        assert torch.equal(dict(restored.named_buffers())[key], value)
    assert all(torch.isfinite(p).all() for p in restored.parameters())
    records, _ = harness.run(monkeypatch, root, tmp_path / "runs", f"{kind}_resume",
                            "--d-in", "128", "--causal-scale", kind, "--epochs", "1",
                            "--init", str(tmp_path / "runs" / kind / "last.pt"), "--mem-frac", ".1")
    assert len(records) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_streaming_and_retained_gradient_graph(monkeypatch):
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    torch.manual_seed(629)
    model = make_model("normalized", torch.float32).cuda()
    with torch.no_grad():
        model.causal_scale.projection.weight.normal_(0, .03)
    x = torch.randn(2, 271, 112, device="cuda")
    full, full_state = model(x)
    prefix, state = model(x[:, :97])
    suffix, state = model(x[:, 97:], state)
    torch.testing.assert_close(torch.cat([prefix, suffix], 1), full, atol=2e-6, rtol=2e-5)
    assert_state_close(state, full_state, 2e-6, 2e-5)
    suffix.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
