"""GRU input-boundary transforms preserve causal state and ordinary checkpoints."""
import copy
import sys

import pytest
import torch
import torch.nn.functional as F

from connectome import train
from connectome.boundary_norm import EPS, BoundaryNorm
from connectome.model import ModelConfig, SeqModel


def make_model(mode="", dtype=torch.float64):
    return SeqModel(ModelConfig(extra={"boundary_norm": mode} if mode else {})).to(dtype)


def assert_state_equal(actual, expected, *, atol=0, rtol=0):
    for left, right in zip((*actual[0], *actual[1]), (*expected[0], *expected[1]), strict=True):
        torch.testing.assert_close(left, right, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_modes_preserve_shared_weights_rng_and_identity_affine(dtype):
    models, random_states = [], []
    for mode in ("", "affine", "layer"):
        torch.manual_seed(614)
        models.append(make_model(mode, dtype))
        random_states.append(torch.get_rng_state())
    plain, affine, layer = models
    expected_keys = {f"boundary_norms.{index}.{name}" for index in range(2) for name in ("weight", "bias")}
    for candidate, state in zip(models[1:], random_states[1:], strict=True):
        assert torch.equal(state, random_states[0])
        assert set(candidate.state_dict()) - set(plain.state_dict()) == expected_keys
        for key, value in plain.state_dict().items():
            assert torch.equal(value, candidate.state_dict()[key])
        assert sum(p.numel() for p in candidate.parameters()) - sum(p.numel() for p in plain.parameters()) == 512
        for boundary in candidate.boundary_norms:
            assert torch.equal(boundary.weight, torch.ones(128, dtype=dtype))
            assert torch.equal(boundary.bias, torch.zeros(128, dtype=dtype))
            assert boundary.eps == EPS == 1e-5
    assert all(torch.equal(value, layer.state_dict()[key]) for key, value in affine.state_dict().items())
    x = torch.randn(2, 31, 112, dtype=dtype)
    with torch.no_grad():
        expected, state = plain(x)
        actual, affine_state = affine(x)
        assert torch.equal(actual, expected)
        assert_state_equal(affine_state, state)
        assert not torch.equal(layer(x)[0], expected)


@pytest.mark.parametrize("mode", ["affine", "layer"])
def test_boundary_formula_is_channel_only_uses_biased_variance_and_is_not_in_place(mode):
    torch.manual_seed(615)
    boundary = BoundaryNorm(5, mode).double()
    with torch.no_grad():
        boundary.weight.copy_(torch.tensor([.3, .7, 1., 1.4, 2.]))
        boundary.bias.copy_(torch.tensor([-.5, -.2, .1, .3, .4]))
    value = torch.randn(2, 7, 5, dtype=torch.float64)
    value[0, 0] = 3.5
    before = value.clone()
    normalized = value
    if mode == "layer":
        centered = value - value.mean(-1, keepdim=True)
        normalized = centered / (centered.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    expected = normalized * boundary.weight + boundary.bias
    actual = boundary(value)
    torch.testing.assert_close(actual, expected, atol=3e-15, rtol=3e-15)
    assert torch.equal(value, before)
    torch.testing.assert_close(boundary(value[:, :3]), actual[:, :3], atol=0, rtol=0)
    torch.testing.assert_close(boundary(value.transpose(0, 1)).transpose(0, 1), actual, atol=0, rtol=0)
    with pytest.raises(ValueError, match="width"):
        boundary(torch.ones(2, 4))


def test_legacy_and_explicit_empty_mode_follow_the_unchanged_forward_path():
    torch.manual_seed(616)
    plain = make_model()
    old_json = plain.cfg.to_json()
    restored = SeqModel(ModelConfig.from_json(old_json)).double()
    restored.load_state_dict(copy.deepcopy(plain.state_dict()), strict=True)
    empty = SeqModel(ModelConfig(extra={"boundary_norm": ""})).double()
    empty.load_state_dict(plain.state_dict(), strict=True)
    assert not hasattr(plain, "boundary_norms") and not hasattr(restored, "boundary_norms")
    assert not hasattr(empty, "boundary_norms")
    x = torch.randn(2, 29, 112, dtype=torch.float64)
    with torch.no_grad():
        features, feature_state = plain.features(x, plain.init_feat_state(x[:, 0]))
        u = F.silu(plain.inp((features - plain.feat_mean) / plain.feat_std))
        first, h0 = plain.rnns[0](u)
        second, h1 = plain.rnns[1](first)
        expected = plain.head(second)
        for candidate in (plain, restored, empty):
            actual, state = candidate(x)
            assert torch.equal(actual, expected)
            assert_state_equal(state, (feature_state, [h0, h1]))
    # Disabling this experiment preserves the existing nonordinary configurations.
    SeqModel(ModelConfig(rnn="lstm", hidden=8, d_in=8, layers=1, residual=True,
                         extra={"boundary_norm": "", "dropout": .1}))


@pytest.mark.parametrize("mode", ["affine", "layer"])
def test_only_the_two_rnn_inputs_are_transformed_and_returned_states_stay_raw(mode):
    torch.manual_seed(617)
    candidate = make_model(mode)
    with torch.no_grad():
        for boundary in candidate.boundary_norms:
            boundary.weight.fill_(1.3)
            boundary.bias.fill_(.2)
    inputs, outputs, states = [], [], []
    handles = []
    for rnn in candidate.rnns:
        handles.append(rnn.register_forward_pre_hook(lambda module, args: inputs.append(args[0].detach().clone())))
        def capture(module, args, result):
            outputs.append(result[0].detach().clone())
            states.append(result[1].detach().clone())
        handles.append(rnn.register_forward_hook(capture))
    x = torch.randn(2, 23, 112, dtype=torch.float64)
    try:
        with torch.no_grad():
            _, state = candidate(x)
    finally:
        for handle in handles:
            handle.remove()
    with torch.no_grad():
        features, _ = candidate.features(x, candidate.init_feat_state(x[:, 0]))
        projected = F.silu(candidate.inp((features - candidate.feat_mean) / candidate.feat_std))
        torch.testing.assert_close(inputs[0], candidate.boundary_norms[0](projected), atol=0, rtol=0)
        torch.testing.assert_close(inputs[1], candidate.boundary_norms[1](outputs[0]), atol=0, rtol=0)
        for got, raw in zip(state[1], states, strict=True):
            assert torch.equal(got, raw)
        assert not torch.equal(state[1][0][0], inputs[1][:, -1])
        carried = copy.deepcopy(state)
        first, _ = candidate(x[:, :4], state)
        assert_state_equal(state, carried)
        second, _ = candidate(x[:, :4], state)
        assert torch.equal(first, second)


@pytest.mark.parametrize("mode", ["affine", "layer"])
def test_learned_transforms_are_chunk_and_prefix_causal_with_roundtrip_state(mode):
    torch.manual_seed(618)
    candidate = make_model(mode)
    x = torch.randn(2, 43, 112, dtype=torch.float64)
    optimizer = torch.optim.Adam(candidate.parameters(), lr=.001)
    optimizer.zero_grad(set_to_none=True)
    candidate(x)[0].square().mean().backward()
    for boundary in candidate.boundary_norms:
        for parameter in boundary.parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert parameter.grad.norm() > 0
    assert all(torch.isfinite(p.grad).all() for p in candidate.parameters())
    optimizer.step()
    with torch.no_grad():
        full, final = candidate(x)
        for width in (1, 13):
            outputs, state = [], None
            for start in range(0, x.shape[1], width):
                prediction, state = candidate(x[:, start:start + width], state)
                outputs.append(prediction)
            torch.testing.assert_close(torch.cat(outputs, 1), full, atol=2e-12, rtol=2e-11)
            assert_state_equal(state, final, atol=2e-12, rtol=2e-11)
        changed = x.clone()
        changed[:, 27:] += 100
        assert torch.equal(candidate(changed)[0][:, :27], full[:, :27])
        restored = SeqModel(ModelConfig.from_json(candidate.cfg.to_json())).double()
        restored.load_state_dict(copy.deepcopy(candidate.state_dict()), strict=True)
        assert restored.cfg.extra["boundary_norm"] == mode
        assert torch.equal(restored(x)[0], full)


@pytest.mark.parametrize("change", [
    {"rnn": "lstm"}, {"rnn": "mingru"}, {"hidden": 64}, {"d_in": 64}, {"d_in": 0},
    {"layers": 1}, {"layers": 3}, {"in_act": "relu"}, {"feat_diff": False},
    {"ema_alphas": (.1,)}, {"head_hidden": 8}, {"residual": True}, {"out_scale": 2.},
])
def test_active_mode_rejects_nonordinary_architecture(change):
    with pytest.raises(ValueError, match="boundary_norm"):
        ModelConfig(extra={"boundary_norm": "layer"}, **change)


@pytest.mark.parametrize("extra", [
    {"dropout": .1}, {"event_rnn": 8}, {"instrument_memory": 8}, {"hist_bins": 4},
    {"hist_readout": True}, {"lattice_aux": "joint"}, {"aux": 1}, {"in_mlp": 8},
    {"causal_scale": "normalized"}, {"input_interaction": "bilinear", "interaction_rank": 4},
    {"events": True}, {"anchor": True}, {"drop_cols": [0]}, {"book_encoder": True},
    {"unknown_future_branch": True},
])
def test_active_mode_rejects_other_active_model_options(extra):
    with pytest.raises(ValueError, match="boundary_norm"):
        ModelConfig(extra={"boundary_norm": "affine", **extra})


@pytest.mark.parametrize("mode", [None, False, 0, "batch", "rms"])
def test_unknown_mode_rejected(mode):
    with pytest.raises(ValueError, match="boundary_norm"):
        ModelConfig(extra={"boundary_norm": mode})


def test_config_mutation_is_revalidated_and_inactive_options_remain_allowed():
    cfg = ModelConfig(extra={"boundary_norm": "layer", "dropout": 0, "future_branch": False})
    SeqModel(cfg)
    cfg.layers = 1
    with pytest.raises(ValueError, match="boundary_norm"):
        SeqModel(cfg)


@pytest.mark.parametrize("option", [
    ["--hidden", "64"], ["--dropout", ".1"], ["--residual"], ["--amp", "bf16"],
    ["--event-aux"], ["--feat-kd-dim", "4"], ["--aug-noise", ".1"],
    ["--input-whiten"], ["--state-replay", "1"], ["--loss", "corr"],
])
def test_invalid_cli_fails_before_data_or_cuda(tmp_path, monkeypatch, option):
    monkeypatch.setattr(sys, "argv", ["train", "--name", "invalid", "--boundary-norm", "layer",
                                      "--cohort-plan", "must_not_open.json", *option])
    monkeypatch.setattr(train.np, "load", lambda *args, **kwargs: pytest.fail("opened data"))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *args: pytest.fail("opened CUDA"))
    monkeypatch.setattr(train, "RUNS", tmp_path / "runs")
    with pytest.raises(SystemExit) as result:
        train.main()
    assert result.value.code == 2 and not (tmp_path / "runs").exists()


@pytest.mark.parametrize("mode", ["", "affine", "layer"])
def test_cli_keeps_label_distillation_and_validation_controls_available(tmp_path, monkeypatch, mode):
    class Captured(Exception):
        pass
    captured = []
    def capture(cfg):
        captured.append(cfg)
        raise Captured
    monkeypatch.setattr(sys, "argv", ["train", "--name", "synthetic", "--boundary-norm", mode,
                                      "--distill", "LA16", "--distill-alpha", "1", "--no-valid-eval"])
    monkeypatch.delenv("CONNECTOME_MEM_FRAC", raising=False)
    # main changes these switches before the intercepted model construction.
    for backend in (torch.backends.cuda.matmul, torch.backends.cudnn):
        monkeypatch.setattr(backend, "allow_tf32", backend.allow_tf32)
    monkeypatch.setattr(train, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(train, "SeqModel", capture)
    monkeypatch.setattr(train, "Split", lambda *args, **kwargs: pytest.fail("opened real data"))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *args: pytest.fail("opened CUDA"))
    with pytest.raises(Captured):
        train.main()
    assert captured[0].extra.get("boundary_norm", "") == mode
