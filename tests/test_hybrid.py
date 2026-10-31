import pytest
import torch

from connectome.hybrid import (
    HybridStack,
    delta_rule_chunked,
    delta_rule_recurrent,
    validate_hybrid,
)


def delta_inputs(L, seed=0):
    g = torch.Generator().manual_seed(seed)
    B, H, dk, dv = 2, 3, 8, 5
    q = torch.randn(B, H, L, dk, generator=g)
    k = torch.nn.functional.normalize(torch.randn(B, H, L, dk, generator=g), dim=-1)
    v = torch.randn(B, H, L, dv, generator=g)
    log_a = -torch.rand(B, H, L, generator=g) * 0.5
    beta = torch.rand(B, H, L, generator=g)
    state = torch.randn(B, H, dk, dv, generator=g)
    return q, k, v, log_a, beta, state


@pytest.mark.parametrize("L,chunk", [(150, 64), (37, 16), (64, 64)])
def test_chunked_delta_rule_matches_the_recurrence(L, chunk):
    args = delta_inputs(L)
    ref_o, ref_s = delta_rule_recurrent(*args)
    o, s = delta_rule_chunked(*args, chunk=chunk)
    torch.testing.assert_close(o, ref_o, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(s, ref_s, rtol=1e-4, atol=1e-4)


def stack(pattern="cgs", window=8):
    torch.manual_seed(0)
    return HybridStack(20, 32, pattern, heads=4, window=window, conv=3, mlp=2.0).eval()


def test_chunked_streaming_equals_one_pass_and_is_causal():
    model = stack()
    u = torch.randn(2, 50, 20)
    with torch.no_grad():
        full, _ = model(u)
        parts, state = [], None
        for a, b in ((0, 7), (7, 8), (8, 30), (30, 50)):
            y, state = model(u[:, a:b], state)
            parts.append(y)
        torch.testing.assert_close(torch.cat(parts, 1), full, rtol=1e-4, atol=1e-4)
        u2 = u.clone()
        u2[:, 30:] += torch.randn(2, 20, 20)
        torch.testing.assert_close(model(u2)[0][:, :30], full[:, :30])


def test_sliding_attention_sees_only_its_window():
    model = stack("s", window=5)
    u = torch.randn(1, 30, 20)
    with torch.no_grad():
        base = model(u)[0]
        u2 = u.clone()
        u2[:, 10] += 3.0
        moved = (model(u2)[0] - base).abs().amax(-1)[0]
    assert moved[:10].max() == 0
    assert (moved[10:15] > 0).all()
    assert moved[15:].max() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention path is CUDA only")
@pytest.mark.parametrize("L,W,seen", [(256, 256, 0), (256, 256, 256), (200, 256, 90), (128, 64, 64)])
def test_cuda_window_attention_matches_the_masked_sdpa(L, W, seen):
    from connectome.hybrid import window_attention_cuda

    g = torch.Generator().manual_seed(L + W + seen)
    q, k, v = (torch.randn(2, 3, n, 16, generator=g).cuda() for n in (L, W + L, W + L))
    pos = torch.arange(W + L, device="cuda")
    qi, kj = pos[W:, None], pos[None, :]
    valid = (kj <= qi) & (qi - kj < W) & (kj >= W - seen)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=valid)
    out = window_attention_cuda(q, k, v, W, seen)
    rows = valid.any(-1)  # rows with no visible key are undefined in both kernels
    assert torch.allclose(out[:, :, rows], ref[:, :, rows], atol=2e-5, rtol=1e-4)


def test_gradients_are_finite_and_patterns_are_validated():
    model = stack().train()
    y, _ = model(torch.randn(2, 40, 20))
    y.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    with pytest.raises(ValueError):
        validate_hybrid("cgx", 32, 4, 8, 3, 2.0)
    with pytest.raises(ValueError):
        validate_hybrid("cg", 30, 4, 8, 3, 2.0)


def test_seq_model_hybrid_streams_like_one_pass():
    from connectome.model import ModelConfig, SeqModel

    cfg = ModelConfig(d_in=32, rnn="hybrid", hidden=32, layers=1,
                      extra={"hybrid": "gcs", "hybrid_heads": 4, "hybrid_window": 6, "hybrid_conv": 3, "hybrid_mlp": 2.0})
    torch.manual_seed(0)
    model = SeqModel(ModelConfig.from_json(cfg.to_json())).eval()
    x = torch.randn(2, 40, 112)
    with torch.no_grad():
        full, _ = model(x)
        a, state = model(x[:, :13])
        b, _ = model(x[:, 13:], state)
    torch.testing.assert_close(torch.cat([a, b], 1), full, rtol=1e-4, atol=1e-4)
    with pytest.raises(ValueError):
        ModelConfig(rnn="hybrid", hidden=32, layers=2, extra={"hybrid": "c"})
