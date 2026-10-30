"""Synthetic CPU checks for the fixed local recurrent attention experiment."""
import io

import pytest
import torch
import torch.nn.functional as F

from connectome.local_attention import BRANCH_SEED, LocalAttentionModel
from connectome.model import ModelConfig, SeqModel
from connectome.train import detach


@pytest.fixture(autouse=True, scope="module")
def bounded_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def make_model(arm="attention", seed=0, nonzero=True, dtype=torch.float32):
    torch.manual_seed(seed)
    model = LocalAttentionModel(arm, seed).to(dtype)
    if nonzero and arm != "base":
        with torch.no_grad():
            model.out_proj.weight.copy_(torch.linspace(-0.4, 0.5, 64).reshape(2, 32))
            model.age_bias.copy_(torch.linspace(-0.7, 0.9, 256).reshape(2, 128))
    return model


def random_rows(batch=2, rows=281, width=112, dtype=torch.float32):
    return torch.randn(batch, rows, width, generator=torch.Generator().manual_seed(17), dtype=dtype)


def state_tensors(state):
    fstate, hs = state
    return [*fstate, *(t for h in hs for t in (h if isinstance(h, tuple) else (h,)))]


def assert_state_close(actual, expected, atol=2e-6, rtol=1e-5):
    a, b = state_tensors(actual), state_tensors(expected)
    assert len(a) == len(b)
    for first, second in zip(a, b):
        torch.testing.assert_close(first, second, atol=atol, rtol=rtol)


def row_oracle(model, hidden, cache=None):
    """Independent row/head loops with an explicitly enumerated causal window."""
    batch, rows, _ = hidden.shape
    q = F.linear(hidden, model.q_proj.weight, model.q_proj.bias).reshape(batch, rows, 2, 16)
    k = F.linear(hidden, model.k_proj.weight, model.k_proj.bias).reshape(batch, rows, 2, 16)
    v = F.silu(F.linear(hidden, model.v_proj.weight, model.v_proj.bias)).reshape(batch, rows, 2, 16)
    prefix = 0 if cache is None else cache[0].shape[1]
    if cache is not None:
        k, v = torch.cat((cache[0], k), 1), torch.cat((cache[1], v), 1)
    batches = []
    for b in range(batch):
        outputs = []
        for t in range(rows):
            current = prefix + t
            start = max(0, current - 127)
            ages = torch.arange(current - start, -1, -1)
            heads = []
            for head in range(2):
                logits = (q[b, t, head] * k[b, start:current + 1, head]).sum(-1) / 4
                weights = (logits + model.age_bias[head, ages]).softmax(0)
                heads.append((weights[:, None] * v[b, start:current + 1, head]).sum(0))
            outputs.append(torch.cat(heads))
        batches.append(torch.stack(outputs))
    return torch.stack(batches)


@pytest.mark.parametrize("seed", [0, 1])
def test_shared_initialization_and_ordinary_rng(seed):
    torch.manual_seed(seed)
    ordinary = SeqModel(ModelConfig())
    expected_rng = torch.get_rng_state()
    models = []
    for arm in ("base", "instant", "attention"):
        model = make_model(arm, seed, nonzero=False)
        models.append(model)
        assert model.cfg == ModelConfig()
        assert torch.equal(torch.get_rng_state(), expected_rng)
        for name, value in ordinary.state_dict().items():
            assert torch.equal(model.state_dict()[name], value), name
    assert set(models[0].state_dict()) == set(ordinary.state_dict())
    for name, value in models[1].state_dict().items():
        assert torch.equal(value, models[2].state_dict()[name]), name
    assert torch.count_nonzero(models[1].out_proj.weight) == 0
    assert torch.count_nonzero(models[1].age_bias) == 0
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(BRANCH_SEED + seed)
        for name in ("q_proj", "k_proj", "v_proj"):
            expected = torch.nn.Linear(128, 32)
            actual = getattr(models[1], name)
            assert torch.equal(actual.weight, expected.weight)
            assert torch.equal(actual.bias, expected.bias)


def test_initial_predictions_and_base_carried_state_match_ordinary_exactly():
    torch.manual_seed(0)
    ordinary = SeqModel(ModelConfig()).eval()
    models = [make_model(arm, nonzero=False).eval() for arm in ("base", "instant", "attention")]
    with torch.no_grad():
        ordinary.feat_mean.copy_(torch.linspace(-1, 1, 224))
        ordinary.feat_std.copy_(torch.linspace(0.5, 2, 224))
        for model in models:
            model.feat_mean.copy_(ordinary.feat_mean)
            model.feat_std.copy_(ordinary.feat_std)
        state = None
        carried = [None] * 3
        for x in random_rows(rows=267).split(89, dim=1):
            expected, state = ordinary(x, state)
            for i, model in enumerate(models):
                actual, carried[i] = model(x, carried[i])
                assert torch.equal(actual, expected)
                assert_state_close((carried[i][0], carried[i][1][:2]), state, atol=0, rtol=0)


def test_instant_is_current_value_branch_without_a_cache():
    model = make_model("instant")
    x = random_rows(rows=19)
    hidden, ordinary_state = model.forward_hidden(x)
    expected = model.head(hidden) + model.out_proj(F.silu(model.v_proj(hidden)))
    actual, state = model(x)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert len(state[1]) == 2
    assert_state_close(state, ordinary_state, atol=0, rtol=0)
    assert not torch.equal(actual, model.head(hidden))
    with torch.no_grad():
        model.q_proj.weight.fill_(100)
        model.k_proj.weight.fill_(-100)
        model.age_bias.fill_(100)
    torch.testing.assert_close(model(x)[0], expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("prefix", [0, 113])
def test_attention_matches_independent_row_oracle(dtype, prefix):
    model = make_model(dtype=dtype)
    hidden = random_rows(rows=267, width=128, dtype=dtype)
    with torch.no_grad():
        cache = None
        if prefix:
            _, cache = model.attention_context(hidden[:, :prefix])
        actual, new_cache = model.attention_context(hidden, cache)
        expected = row_oracle(model, hidden, cache)
    tol = 1e-6 if dtype == torch.float32 else 2e-13
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    assert new_cache[0].shape == new_cache[1].shape == (2, 127, 2, 16)
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("arm", ["instant", "attention"])
def test_arbitrary_chunks_and_one_step_match_full_model(arm):
    model = make_model(arm).eval()
    x = random_rows(batch=1)
    with torch.no_grad():
        full, full_state = model(x)
        for cuts in ([1] * x.shape[1], [1, 7, 128, 3, 97, 45]):
            state, outputs, offset = None, [], 0
            for size in cuts:
                output, state = model(x[:, offset:offset + size], state)
                outputs.append(output)
                offset += size
            assert offset == x.shape[1]
            torch.testing.assert_close(torch.cat(outputs, 1), full, atol=2e-6, rtol=1e-5)
            assert_state_close(state, full_state)


@pytest.mark.parametrize("arm", ["instant", "attention"])
def test_prefix_is_invariant_to_future_inputs_and_sequence_reset(arm):
    model = make_model(arm).eval()
    x = random_rows(rows=269)
    modified = x.clone()
    modified[:, 129:] = modified[:, 129:] * -7 + 11
    with torch.no_grad():
        full, first_state = model(x)
        altered, _ = model(modified)
        prefix, _ = model(x[:, :129])
        torch.testing.assert_close(full[:, :129], altered[:, :129], atol=0, rtol=0)
        torch.testing.assert_close(full[:, :129], prefix, atol=2e-6, rtol=1e-5)
        other = x[:, :11] + 0.5
        continued, _ = model(other, first_state)
        reset, reset_state = model(other)
        fresh, fresh_state = make_model(arm).eval()(other)
    assert not torch.allclose(continued, reset)
    torch.testing.assert_close(reset, fresh, atol=0, rtol=0)
    assert_state_close(reset_state, fresh_state, atol=0, rtol=0)


def test_uniform_attention_evicts_oldest_row_and_keeps_compact_cache():
    model = make_model(dtype=torch.float64)
    with torch.no_grad():
        model.q_proj.weight.zero_()
        model.q_proj.bias.zero_()
        model.k_proj.weight.zero_()
        model.k_proj.bias.zero_()
        model.age_bias.zero_()
        hidden = random_rows(rows=389, width=128, dtype=torch.float64)
        actual, cache = model.attention_context(hidden)
        values = F.silu(model.v_proj(hidden))
        for row in (0, 1, 126, 127, 128, 255, 256, 388):
            expected = values[:, max(0, row - 127):row + 1].mean(1)
            torch.testing.assert_close(actual[:, row], expected, atol=2e-13, rtol=2e-13)
        torch.testing.assert_close(cache[1].flatten(2), values[:, -127:], atol=0, rtol=0)
        for tensor in cache:
            assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
        _, empty_cache = model.attention_context(hidden[:, :1])
        assert empty_cache[0].shape == (2, 1, 2, 16)


def test_softmax_remains_finite_with_large_logits():
    model = make_model()
    hidden = random_rows(batch=1, rows=33, width=128)
    with torch.no_grad():
        model.q_proj.weight.zero_()
        model.q_proj.bias.fill_(1000)
        model.k_proj.weight.zero_()
        model.k_proj.bias.zero_()
        model.k_proj.weight[:, 0].fill_(10)
        actual, _ = model.attention_context(hidden)
        expected = row_oracle(model, hidden)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_query_blocks_bound_score_storage_without_resetting_history(monkeypatch):
    model = make_model()
    hidden = random_rows(batch=1, rows=1001, width=128)
    observed = []
    original = model._attend_block

    def inspect_block(queries, keys, values, query_start, key_start):
        observed.append((queries.shape[1], keys.shape[1], query_start - key_start))
        return original(queries, keys, values, query_start, key_start)

    monkeypatch.setattr(model, "_attend_block", inspect_block)
    with torch.no_grad():
        model.attention_context(hidden)
    assert len(observed) == 8
    assert all(queries <= 128 and keys <= 255 for queries, keys, _ in observed)
    assert observed[0][2] == 0
    assert all(history == 127 for _, _, history in observed[1:])


def test_attention_gradients_cross_blocks_only_within_causal_window():
    model = make_model(dtype=torch.float64)
    hidden = random_rows(batch=1, rows=260, width=128, dtype=torch.float64).requires_grad_()
    context, cache = model.attention_context(hidden)
    model.out_proj(context[:, 128]).sum().backward()
    assert torch.count_nonzero(hidden.grad[:, 0]) == 0
    assert torch.count_nonzero(hidden.grad[:, 129:]) == 0
    assert (hidden.grad[:, 1:129].abs().sum(-1) > 0).all()
    assert all(t.grad_fn is not None for t in cache)


def test_chunked_attention_has_same_live_gradients_as_full_attention():
    model = make_model(dtype=torch.float64)
    hidden = random_rows(batch=1, rows=267, width=128, dtype=torch.float64).requires_grad_()
    full, _ = model.attention_context(hidden)
    first, cache = model.attention_context(hidden[:, :131])
    second, _ = model.attention_context(hidden[:, 131:], cache)
    chunked = torch.cat((first, second), 1)
    inputs = (hidden, model.q_proj.weight, model.k_proj.weight, model.v_proj.weight,
              model.out_proj.weight, model.age_bias)
    gradients = torch.autograd.grad(model.out_proj(full).square().sum(), inputs)
    carried_gradients = torch.autograd.grad(model.out_proj(chunked).square().sum(), inputs)
    for actual, expected in zip(carried_gradients, gradients):
        torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-11)


@pytest.mark.parametrize("detached", [False, True])
def test_train_detach_cuts_all_carried_gradients(detached):
    model = make_model()
    previous = random_rows(batch=1, rows=133).requires_grad_()
    current = random_rows(batch=1, rows=7).requires_grad_()
    _, live_state = model(previous)
    for tensor in live_state[1][-1]:
        tensor.retain_grad()
    state = detach(live_state) if detached else live_state
    if detached:
        assert all(not t.requires_grad and t.grad_fn is None for t in state_tensors(state))
    model(current, state)[0].square().sum().backward()
    assert torch.isfinite(current.grad).all() and torch.count_nonzero(current.grad) > 0
    if detached:
        assert previous.grad is None
        assert all(t.grad is None for t in live_state[1][-1])
    else:
        assert torch.count_nonzero(previous.grad) > 0
        assert all(t.grad is not None and torch.count_nonzero(t.grad) > 0 for t in live_state[1][-1])


def test_zero_output_learns_before_upstream_attention_gradients():
    model = make_model(nonzero=False)
    x = random_rows(rows=13)
    target = x[..., :2].tanh()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    branch = (model.q_proj.weight, model.k_proj.weight, model.v_proj.weight, model.age_bias)
    F.mse_loss(model(x)[0], target).backward()
    assert torch.count_nonzero(model.out_proj.weight.grad) > 0
    assert all(torch.count_nonzero(parameter.grad) == 0 for parameter in branch)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    F.mse_loss(model(x)[0], target).backward()
    for parameter in branch:
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0


def test_synthetic_loss_is_finite_and_learnable():
    model = make_model(nonzero=False)
    x = random_rows(rows=16)
    target = x[..., :2].tanh()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    initial = F.mse_loss(model(x)[0], target).item()
    for _ in range(35):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x)[0], target)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
    final = F.mse_loss(model(x)[0], target).item()
    assert final < initial * 0.2


@pytest.mark.parametrize("arm", ["base", "instant", "attention"])
def test_checkpoint_and_carried_state_round_trip(arm):
    model = make_model(arm).eval()
    x = random_rows(rows=153)
    with torch.no_grad():
        _, state = model(x[:, :135])
        payload = io.BytesIO()
        torch.save({"model": model.state_dict(), "state": detach(state, clone=True)}, payload)
        payload.seek(0)
        saved = torch.load(payload, weights_only=True)
        restored = make_model(arm, seed=5).eval()
        restored.load_state_dict(saved["model"])
        actual, actual_state = restored(x[:, 135:], saved["state"])
        expected, expected_state = model(x[:, 135:], state)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert_state_close(actual_state, expected_state, atol=0, rtol=0)


def test_invalid_arm_and_cache_are_rejected():
    with pytest.raises(ValueError, match="arm"):
        LocalAttentionModel("other")
    model = make_model()
    hidden = random_rows(rows=3, width=128)
    for shape in ((2, 128, 2, 16), (1, 3, 2, 16), (2, 3, 1, 32)):
        cache = (torch.zeros(shape), torch.zeros(shape))
        with pytest.raises(ValueError, match="cache must have shape"):
            model.attention_context(hidden, cache)
    cache = (torch.zeros(2, 3, 2, 16, dtype=torch.float64),) * 2
    with pytest.raises(ValueError, match="dtype and device"):
        model.attention_context(hidden, cache)
