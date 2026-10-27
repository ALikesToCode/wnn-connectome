"""Chunked feature computation must equal one pass over the whole sequence (training carries state)."""
import torch

from connectome.model import ModelConfig, SeqModel


def _seq(b=3, t=700, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, t, 112, generator=g)
    # hold rows constant at random places so some groups do not change on every row
    hold = torch.rand(b, t, generator=g) < 0.6
    for i in range(1, t):
        x[:, i] = torch.where(hold[:, i, None], x[:, i - 1], x[:, i])
    return x


def test_chunked_features_match_full_pass():
    cfg = ModelConfig(ema_alphas=(0.1,), extra={"events": True, "anchor": True})
    m = SeqModel(cfg)
    x = _seq()
    full, _ = m.features(x, m.init_feat_state(x[:, 0]))
    assert full.shape[-1] == cfg.n_feat
    st, parts = m.init_feat_state(x[:, 0]), []
    for s in range(0, x.shape[1], 128):
        f, st = m.features(x[:, s:s + 128], st)
        parts.append(f)
    torch.testing.assert_close(torch.cat(parts, 1), full, rtol=1e-5, atol=1e-5)


def test_event_age_and_anchor_values():
    m = SeqModel(ModelConfig(feat_diff=False, extra={"events": True, "anchor": True}))
    x = torch.zeros(1, 5, 112)
    x[0, 2, 0] = 1.0                      # i0 price group changes at row 2 and back at row 3
    f, _ = m.features(x, m.init_feat_state(x[:, 0]))
    g = 7
    chg, log_age = f[0, :, 112:112 + g], f[0, :, 112 + g:112 + 2 * g]
    assert chg[:, 0].tolist() == [0, 0, 1, 1, 0]
    assert torch.allclose(torch.expm1(log_age[:, 0]), torch.tensor([1., 2., 0., 0., 1.]))
    anchor = f[0, :, -112]                # column 0 minus its expanding mean
    torch.testing.assert_close(anchor, torch.tensor([0., 0., 1 - 1 / 3, -1 / 4, -1 / 5]))
