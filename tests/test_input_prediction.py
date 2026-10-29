"""Future-input targets cannot leak into the causal predictor or its checkpoint."""
import copy

import pytest
import torch

from connectome.input_prediction import (
    HORIZONS,
    InnovationStats,
    InputPredictionHead,
    eligible_bounds,
    innovation_targets,
    normalized_mse,
    normalized_mse_metrics,
    validate_horizons,
)
from connectome.model import ModelConfig, SeqModel


def literal(x, start, stop, horizons):
    # Subtract before averaging so the reference itself preserves small innovations.
    return torch.stack([torch.cat([(x[:, t + 1:t + h + 1].double() - x[:, t:t + 1].double()).mean(1)
                                  for h in horizons], -1) for t in range(start, stop)], 1).float()


@pytest.mark.parametrize("start,stop", [(0, 1), (0, 9), (3, 8), (8, 9)])
def test_targets_match_literal_horizon_major_means_and_complete_end_window(start, stop):
    generator = torch.Generator().manual_seed(71)
    x = torch.randn(2, 13, 3, generator=generator, dtype=torch.float64)
    horizons = (1, 2, 4)
    actual = innovation_targets(x, start, stop, horizons)
    assert actual.shape == (2, stop - start, 9) and actual.dtype == torch.float32
    torch.testing.assert_close(actual, literal(x, start, stop, horizons), rtol=0, atol=0)


def test_channels_sequences_and_horizons_do_not_roll_into_each_other():
    t = torch.arange(11, dtype=torch.float32)
    x = torch.stack([torch.stack([t, -2 * t], -1), torch.stack([100 + 3 * t, 50 - t], -1)])
    actual = innovation_targets(x, 3, 7, (1, 4))
    expected = torch.tensor([[1., -2., 2.5, -5.], [3., -1., 7.5, -2.5]])[:, None].expand(-1, 4, -1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_only_chunk_plus_future_extension_is_read_and_input_is_not_mutated():
    x = torch.randn(2, 80, 3, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        x[:, :40] = float("nan")
        x[:, 54:] = float("nan")
    original = x.detach().clone()
    target = innovation_targets(x, 40, 50, (1, 4))
    assert not target.requires_grad and target.grad_fn is None and x.grad is None
    torch.testing.assert_close(target, literal(x, 40, 50, (1, 4)), atol=0, rtol=0)
    torch.testing.assert_close(x, original, atol=0, rtol=0, equal_nan=True)


def test_future_dependence_stops_at_each_individual_horizon():
    x = torch.randn(2, 30, 2)
    before = innovation_targets(x, 10, 11, (2, 5))
    beyond = x.clone()
    beyond[:, 16:] = 999
    torch.testing.assert_close(innovation_targets(beyond, 10, 11, (2, 5)), before, atol=0, rtol=0)
    within = x.clone()
    within[:, 15] += 10
    after = innovation_targets(within, 10, 11, (2, 5))
    torch.testing.assert_close(after[..., :2], before[..., :2], atol=0, rtol=0)
    torch.testing.assert_close(after[..., 2:] - before[..., 2:], torch.full((2, 1, 2), 2.))


def test_local_float64_anchor_preserves_small_changes_on_large_levels():
    t = torch.arange(20_000, dtype=torch.float64)
    x = (1e12 + (t % 7) * .125)[None, :, None].expand(2, -1, 3).clone()
    actual = innovation_targets(x, 18_000, 18_011, HORIZONS)
    torch.testing.assert_close(actual, literal(x, 18_000, 18_011, HORIZONS), rtol=0, atol=0)
    chunked = torch.cat([innovation_targets(x, a, b, HORIZONS) for a, b in ((18_000, 18_004), (18_004, 18_011))], 1)
    torch.testing.assert_close(actual, chunked, rtol=0, atol=0)


@pytest.mark.parametrize("horizons", [(), (0,), (-1,), (1, 1), (2, 1), (1.0,), (True,)])
def test_invalid_horizons_fail(horizons):
    with pytest.raises(ValueError, match="horizons"):
        validate_horizons(horizons)


@pytest.mark.parametrize("start,stop", [(-1, 3), (0, 0), (3, 2), (0, 7), (False, 3), (0, 3.0)])
def test_invalid_target_bounds_fail(start, stop):
    with pytest.raises(ValueError, match="bounds"):
        innovation_targets(torch.ones(2, 10, 3), start, stop, (4,))


def test_bounds_match_common_warmup_and_censoring_rule():
    assert eligible_bounds(20_000) == (99, 19_744)
    assert eligible_bounds(8, (1, 3), warmup=2) == (2, 5)
    for length, warmup in ((355, 99), (20_000, -1), (True, 0)):
        with pytest.raises(ValueError, match="eligible"):
            eligible_bounds(length, warmup=warmup)


@pytest.mark.parametrize("bad", [torch.ones(3, 4), torch.ones(1, 4, 2, dtype=torch.int64), torch.empty(0, 4, 2)])
def test_bad_input_shape_or_dtype_fails(bad):
    with pytest.raises(ValueError, match="floating"):
        innovation_targets(bad, 0, 1, (1,))


def test_nonfinite_selected_window_fails():
    x = torch.ones(1, 5, 2)
    x[:, 2, 0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        innovation_targets(x, 0, 2, (1,))


def fitted(values, blocks):
    stats = InnovationStats(channels=2, horizons=(1, 4))
    for block in blocks:
        stats.update(values[block])
    return stats.finalize(torch.tensor([2., 5.]))


def test_statistics_match_literal_rms_without_centering_and_merge_in_any_order():
    generator = torch.Generator().manual_seed(72)
    values = torch.randn(67, 3, 4, generator=generator, dtype=torch.float64) + torch.tensor([3., -2., 0., 8.])
    expected_mean = values.mean((0, 1))
    expected_scale = values.square().mean((0, 1)).sqrt()
    for blocks in ([slice(None)], [slice(0, 19), slice(19, 51), slice(51, None)],
                   [slice(51, None), slice(0, 19), slice(19, 51)]):
        result = fitted(values, blocks)
        assert result["count"] == 201 and result["horizons"] == (1, 4) and result["channels"] == 2
        assert result["mean"].dtype == result["scale"].dtype == torch.float64
        assert result["mean"].device.type == result["scale"].device.type == "cpu"
        torch.testing.assert_close(result["mean"], expected_mean, rtol=1e-14, atol=1e-14)
        torch.testing.assert_close(result["scale"], expected_scale, rtol=1e-14, atol=1e-14)
        assert not torch.allclose(result["scale"], values.std((0, 1), correction=0))


def test_constant_channels_use_raw_std_floor_and_finalize_does_not_alias_accumulator():
    stats = InnovationStats(channels=2, horizons=(1, 4))
    values = torch.tensor([[0., 3., 0., -2.]]).expand(9, -1).requires_grad_(True)
    stats.update(values)
    result = stats.finalize(torch.tensor([2., 500.], requires_grad=True))
    torch.testing.assert_close(result["scale"], torch.tensor([.02, 5., .02, 5.], dtype=torch.float64))
    assert not result["mean"].requires_grad and not result["scale"].requires_grad and values.grad is None
    result["mean"].fill_(99)
    torch.testing.assert_close(stats.finalize([2., 500.])["mean"], torch.tensor([0., 3., 0., -2.], dtype=torch.float64))


def test_statistics_reject_empty_wrong_width_nonfinite_and_bad_raw_scales():
    stats = InnovationStats(channels=2, horizons=(1,))
    with pytest.raises(ValueError, match="empty"):
        stats.finalize([1., 1.])
    for block in (torch.empty(0, 2), torch.ones(3, 3), torch.full((3, 2), float("nan"))):
        with pytest.raises(ValueError):
            stats.update(block)
    stats.update(torch.ones(3, 2))
    for raw_std in ([1.], [0., 1.], [-1., 1.], [float("inf"), 1.]):
        with pytest.raises(ValueError, match="raw_feature_std"):
            stats.finalize(raw_std)


def test_normalized_losses_keep_targets_uncentered_and_compare_fixed_baselines():
    targets = torch.tensor([[[2., -6.], [4., -3.]]], requires_grad=True)
    scale = torch.tensor([2., 3.], requires_grad=True)
    prediction = torch.tensor([[[.5, -1.], [1., 0.]]], requires_grad=True)
    expected = (prediction - targets.detach() / scale.detach()).square().mean()
    loss = normalized_mse(prediction, targets, scale)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert prediction.grad.abs().sum() > 0 and targets.grad is None and scale.grad is None
    metrics = normalized_mse_metrics(prediction, targets, scale, torch.tensor([2., -3.]))
    assert metrics["count"] == 2 and metrics["prediction"] == pytest.approx(float(expected.detach()))
    assert metrics["zero"] == pytest.approx(2.5) and metrics["fit_mean"] == pytest.approx(.5)
    torch.testing.assert_close(metrics["per_component"]["zero"], torch.tensor([2.5, 2.5], dtype=torch.float64))
    for key in ("prediction", "zero", "fit_mean"):
        assert not metrics["per_component"][key].requires_grad


def test_persistence_and_fitted_constant_baselines_have_expected_errors():
    target = torch.tensor([[3., -8.]]).expand(7, -1)
    scale = torch.tensor([1.5, 2.])
    metrics = normalized_mse_metrics(torch.zeros_like(target), target, scale, target[0])
    assert metrics["prediction"] == metrics["zero"] == 10 and metrics["fit_mean"] == 0
    assert normalized_mse(target / scale, target, scale) == 0


def test_metric_row_counts_allow_exact_unequal_batch_aggregation():
    generator = torch.Generator().manual_seed(73)
    target = torch.randn(9, 4, 6, generator=generator)
    pred = torch.randn(9, 4, 6, generator=generator)
    scale, mean = torch.arange(1, 7).float(), torch.arange(6).float()
    full = normalized_mse_metrics(pred, target, scale, mean)
    parts = [normalized_mse_metrics(pred[s], target[s], scale, mean) for s in (slice(0, 2), slice(2, None))]
    for key in ("prediction", "zero", "fit_mean"):
        assert sum(p["count"] * p[key] for p in parts) / full["count"] == pytest.approx(full[key], abs=1e-14)


@pytest.mark.parametrize("fault", ["shape", "zero_scale", "nan_target", "nan_prediction", "mean_width"])
def test_bad_loss_inputs_fail_explicitly(fault):
    target, pred, scale, mean = torch.ones(2, 3), torch.zeros(2, 3), torch.ones(3), torch.zeros(3)
    if fault == "shape":
        pred = pred[:, :2]
    elif fault == "zero_scale":
        scale[0] = 0
    elif fault == "nan_target":
        target[0, 0] = float("nan")
    elif fault == "nan_prediction":
        pred[0, 0] = float("nan")
    else:
        mean = mean[:2]
    with pytest.raises(ValueError):
        normalized_mse_metrics(pred, target, scale, mean)


@pytest.mark.parametrize("hidden_head", [0, 6])
def test_auxiliary_training_updates_trunk_and_auxiliary_head_only(hidden_head):
    torch.manual_seed(74)
    cfg = ModelConfig(hidden=8, d_in=8, layers=2, head_hidden=hidden_head)
    model = SeqModel(cfg)
    before = copy.deepcopy(model.state_dict())
    for name, parameter in model.named_parameters():
        if name.startswith("head"):
            parameter.grad = torch.ones_like(parameter)
    aux = InputPredictionHead(8, channels=3, horizons=(1, 4)).attach(model)
    assert set(model.state_dict()) == set(before) and set(aux.state_dict()) == {"head.weight", "head.bias"}
    assert not {id(p) for p in aux.parameters()} & {id(p) for p in model.parameters()}
    model(torch.randn(2, 20, 112))
    pred = aux.predict(lo=3, hi=17)
    assert pred.shape == (2, 14, 6)
    loss = normalized_mse(pred, torch.randn_like(pred), torch.ones(6))
    loss.backward()
    for name, parameter in model.named_parameters():
        if name.startswith("head"):
            assert parameter.grad is None and not parameter.requires_grad
        else:
            assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in aux.parameters())
    optimizer = torch.optim.AdamW([*model.parameters(), *aux.parameters()], lr=.01, weight_decay=.1)
    optimizer.step()
    for name, value in model.state_dict().items():
        if name.startswith("head"):
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    fresh = SeqModel(cfg)
    fresh.load_state_dict(model.state_dict(), strict=True)
    aux.detach()
    assert aux.top is None and aux._handle is None and not aux._frozen
    assert all(p.requires_grad for p in model.parameters())


def test_hook_captures_eval_clears_and_restores_original_freeze_flags():
    model = SeqModel(ModelConfig(hidden=8, d_in=8))
    model.head.weight.requires_grad_(False)
    original_hooks = len(model.rnns[-1]._forward_hooks)
    aux = InputPredictionHead(8, channels=2, horizons=(1,)).attach(model)
    with pytest.raises(ValueError, match="already attached"):
        aux.attach(model)
    with pytest.raises(RuntimeError, match="forward"):
        aux.predict()
    model.eval()
    with torch.no_grad():
        model(torch.randn(1, 7, 112))
        assert aux.predict().shape == (1, 7, 2)
    aux.clear()
    assert aux.top is None
    model(torch.randn(1, 5, 112))
    with pytest.raises(ValueError, match="slice"):
        aux.predict(lo=3, hi=2)
    aux.detach()
    aux.detach()
    assert len(model.rnns[-1]._forward_hooks) == original_hooks and aux.top is None
    assert not model.head.weight.requires_grad and model.head.bias.requires_grad
    model(torch.randn(1, 6, 112))
    assert aux.top is None


def test_wrong_backbone_or_capture_width_fails_without_retained_activations():
    aux = InputPredictionHead(7, channels=2, horizons=(1,))
    with pytest.raises(ValueError, match="recurrent"):
        aux.attach(torch.nn.Linear(3, 2))
    model = SeqModel(ModelConfig(hidden=8, d_in=8))
    aux.attach(model)
    with pytest.raises(ValueError, match="width"):
        model(torch.randn(1, 6, 112))
    assert aux.top is None
    aux.detach()
