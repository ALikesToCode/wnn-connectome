"""Synthetic evidence for block-delayed observable-error memory."""
import copy

import numpy as np
import pytest
import torch

from connectome.fast_memory import (
    BLOCK_ROWS,
    DECAY,
    NORMALIZATION_EPS,
    STEP_SIZE,
    WINDOW_ROWS,
    FastMemory,
)


def nonzero_model(mode="delta", rank=4):
    with torch.random.fork_rng():
        torch.manual_seed(190)
        model = FastMemory(mode, rank).double()
        with torch.no_grad():
            model.head.weight.normal_(0, .7)
            model.head.bias.normal_(0, .1)
    return model


def literal(model, features):
    """Row-wise reference: no block matrix-products or shifted vector construction."""
    results = []
    for sample in features:
        memory = torch.zeros(model.rank, model.rank, dtype=sample.dtype)
        previous = torch.zeros(model.rank, dtype=sample.dtype)
        auto, cross = torch.zeros_like(memory), torch.zeros_like(memory)
        predictions = []
        count = 0
        for row in sample:
            key, query = model.key(row), model.query(row)
            key = key / torch.sqrt((key * key).sum() + NORMALIZATION_EPS)
            query = query / torch.sqrt((query * query).sum() + NORMALIZATION_EPS)
            value = torch.tanh(model.value(row[112:]))
            predictions.append(model.head(memory @ query))
            auto = auto + torch.outer(previous, previous)
            cross = cross + torch.outer(value, previous)
            previous = key
            count += 1
            if count == BLOCK_ROWS:
                change = cross / count
                if model.mode == "delta":
                    change = change - memory @ (auto / count)
                memory = DECAY * memory + STEP_SIZE * change
                auto, cross = torch.zeros_like(memory), torch.zeros_like(memory)
                count = 0
        results.append(torch.stack(predictions))
    return torch.stack(results)


@pytest.mark.parametrize("mode", ["delta", "hebbian"])
@pytest.mark.parametrize("length", [1, 15, 16, 17, 31, 32, 47, 512])
def test_matches_literal_previous_key_current_value_updates(mode, length):
    model = nonzero_model(mode)
    x = torch.randn(2, length, 224, generator=torch.Generator().manual_seed(27), dtype=torch.float64)
    actual = model(x)
    expected = literal(model, x)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-13)
    torch.testing.assert_close(actual[:, :16], model.head.bias.expand_as(actual[:, :16]), rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["delta", "hebbian"])
def test_zero_head_preserves_base_prediction_and_modes_share_initial_parameters(mode):
    torch.manual_seed(831)
    model = FastMemory(mode)
    x = torch.randn(3, 512, 224)
    base = torch.randn(3, 512, 2)
    result = model(x)
    assert torch.equal(result, torch.zeros_like(result))
    assert torch.equal(base + result, base)
    torch.manual_seed(831)
    other = FastMemory("delta" if mode == "hebbian" else "hebbian")
    assert all(torch.equal(value, other.state_dict()[name]) for name, value in model.state_dict().items())


@pytest.mark.parametrize("mode", ["delta", "hebbian"])
def test_prefix_causality_and_block_boundary(mode):
    model = nonzero_model(mode)
    x = torch.randn(2, 80, 224, generator=torch.Generator().manual_seed(81), dtype=torch.float64)
    with torch.no_grad():
        expected = model(x)
        for stop in (1, 15, 16, 17, 31, 32, 51):
            torch.testing.assert_close(model(x[:, :stop]), expected[:, :stop], rtol=1e-12, atol=1e-13)
            changed = x.clone()
            changed[:, stop:] += 20
            torch.testing.assert_close(model(changed)[:, :stop], expected[:, :stop], rtol=0, atol=0)
        # Current observations cannot change earlier predictions from this block.
        changed = x.clone()
        changed[:, 31, 112:] += 50
        got = model(changed)
        torch.testing.assert_close(got[:, :31], expected[:, :31], rtol=0, atol=0)
        assert not torch.equal(got[:, 32:48], expected[:, 32:48])


@pytest.mark.parametrize("mode", ["delta", "hebbian"])
def test_independent_windows_reset_memory_and_previous_key(mode):
    model = nonzero_model(mode)
    x = torch.randn(2, 512, 224, generator=torch.Generator().manual_seed(25), dtype=torch.float64)
    with torch.no_grad():
        batched = model(x)
        torch.testing.assert_close(model(x[1:]), batched[1:], rtol=1e-12, atol=1e-13)
        model(x[:1] * 100)
        torch.testing.assert_close(model(x[1:]), batched[1:], rtol=1e-12, atol=1e-13)
    with pytest.raises(ValueError, match="1..512"):
        model(torch.cat([x, x], 1))


@pytest.mark.parametrize("mode", ["delta", "hebbian"])
def test_target_gradient_reaches_every_projection_through_updates(mode):
    model = nonzero_model(mode)
    x = torch.randn(2, 49, 224, generator=torch.Generator().manual_seed(86), dtype=torch.float64,
                    requires_grad=True)
    model(x)[:, 32:].square().mean().backward()
    for projection in (model.key, model.query, model.value, model.head):
        for parameter in projection.parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert parameter.grad.norm() > 0
    assert torch.isfinite(x.grad).all() and x.grad[:, :16].norm() > 0


def association_task():
    generator = torch.Generator().manual_seed(2026102913)
    categories = torch.arange(16).remainder(2).expand(64, 3, 16).clone()
    for window in categories:
        for block in window:
            block.copy_(block[torch.randperm(16, generator=generator)])
    categories = categories.flatten(1)
    latent = torch.randn(64, 2, generator=generator) * .3
    labels = latent[:, None] * (1 - 2 * categories[..., None])
    features = torch.zeros(64, 48, 224)
    features[..., :2] = torch.nn.functional.one_hot(categories, 2).float()
    features[:, 1:, 112:114] = labels[:, :-1]
    return features, labels


@pytest.mark.parametrize("mode", ["delta", "hebbian"])
def test_learns_a_synthetic_observable_transition_association(mode):
    features, target = association_task()
    torch.manual_seed(2026102913)
    model = FastMemory(mode, rank=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=.02)
    initial = float((model(features)[:, 16:] - target[:, 16:]).square().mean().detach())
    for _ in range(160):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(features)[:, 16:] - target[:, 16:]).square().mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
    final = float((model(features)[:, 16:] - target[:, 16:]).square().mean().detach())
    for projection in (model.key, model.query, model.value):
        assert projection.weight.grad.norm() > 0
    ablated = copy.deepcopy(model)
    with torch.no_grad():
        ablated.key.weight.zero_()
        ablated.key.bias.fill_(1)
        constant_key = float((ablated(features)[:, 16:] - target[:, 16:]).square().mean())
    print(f"{mode} association MSE: initial={initial:.8f}, final={final:.8f}, constant_key={constant_key:.8f}")
    assert final <= .35 * initial


def test_exports_independent_contiguous_float32_linear_arrays():
    model = nonzero_model()
    arrays = model.export_arrays()
    assert set(arrays) == set(model.state_dict())
    for name, value in arrays.items():
        assert value.dtype == np.float32 and value.flags.c_contiguous
        np.testing.assert_array_equal(value, model.state_dict()[name].float().numpy())
    arrays["head.weight"][:] = 999
    assert not torch.all(model.head.weight == 999)
    with torch.no_grad():
        model.key.weight[0, 0] = float("inf")
    with pytest.raises(ValueError, match="nonfinite"):
        model.export_arrays()


@pytest.mark.parametrize("mode,rank", [("other", 8), ("delta", 0), ("delta", -1),
                                      ("delta", True), ("delta", 2.5)])
def test_invalid_configuration(mode, rank):
    with pytest.raises(ValueError):
        FastMemory(mode, rank)


@pytest.mark.parametrize("shape", [(0, 16, 224), (2, 0, 224), (2, WINDOW_ROWS + 1, 224),
                                  (2, 16, 223), (16, 224)])
def test_invalid_window_shapes(shape):
    with pytest.raises(ValueError, match="features"):
        FastMemory()(torch.ones(shape))


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_features_fail(value):
    x = torch.zeros(2, 17, 224)
    x[0, 0, 0] = value
    with pytest.raises(ValueError, match="finite"):
        FastMemory()(x)
