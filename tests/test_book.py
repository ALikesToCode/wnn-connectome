"""Book depth is a spatial axis; neither it nor feature construction may mix future rows."""
import pytest
import torch

from connectome.book import BookEncoder
from connectome.export import export_submission
from connectome.model import ModelConfig, SeqModel


def test_book_channels_preserve_instrument_and_depth():
    model = BookEncoder(12)
    seen = []
    hook = model.conv1.register_forward_pre_hook(lambda _, a: seen.append(a[0].detach().clone()))
    f = torch.arange(224).float().reshape(1, 1, 224)
    assert model(f).shape == (1, 1, 12)
    hook.remove()
    for i, off in enumerate((0, 52)):
        expected = torch.stack([f[0, 0, block + off + side:block + off + side + 11]
                                for block in (0, 112) for side in (0, 11, 22, 33)])
        torch.testing.assert_close(seen[0][i], expected)


@torch.no_grad()
def test_book_model_prefix_and_chunked_parity():
    torch.manual_seed(11)
    m = SeqModel(ModelConfig(hidden=16, d_in=16, extra={"book_encoder": True})).eval()
    x = torch.randn(2, 53, 112)
    full = m(x)[0]
    changed = x.clone()
    changed[:, 23:] += 7
    torch.testing.assert_close(m(changed)[0][:, :23], full[:, :23], atol=1e-6, rtol=1e-5)
    state, parts = None, []
    for s in range(0, x.shape[1], 11):
        p, state = m(x[:, s:s + 11], state)
        parts.append(p)
    torch.testing.assert_close(torch.cat(parts, 1), full, atol=1e-6, rtol=1e-5)


def test_book_encoder_receives_gradients():
    torch.manual_seed(12)
    m = SeqModel(ModelConfig(hidden=8, d_in=8, extra={"book_encoder": True}))
    p, _ = m(torch.randn(2, 19, 112))
    p.square().mean().backward()
    for param in m.book_encoder.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0


def test_book_encoder_composes_with_input_mlp():
    m = SeqModel(ModelConfig(hidden=8, d_in=8, extra={"book_encoder": True, "in_mlp": 12}))
    p, _ = m(torch.randn(2, 19, 112))
    assert p.shape == (2, 19, 2)
    with pytest.raises(ValueError, match="drop_cols"):
        SeqModel(ModelConfig(extra={"book_encoder": True, "drop_cols": [104]}))


@pytest.mark.parametrize("kw", [{"feat_diff": False}, {"d_in": 0}])
def test_book_encoder_requires_known_feature_layout(kw):
    with pytest.raises(ValueError, match="first differences"):
        SeqModel(ModelConfig(extra={"book_encoder": True}, **kw))


def test_unsupported_book_runtime_cannot_be_exported(tmp_path):
    m = SeqModel(ModelConfig(hidden=8, d_in=8, extra={"book_encoder": True}))
    with pytest.raises(ValueError, match="book_encoder"):
        export_submission([m], [1.0], tmp_path / "book")
    assert not (tmp_path / "book").exists()
