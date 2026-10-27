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


def test_event_scan_matches_stepwise_reference():
    from connectome.model import event_scan
    torch.manual_seed(0)
    rnn = torch.nn.GRU(5, 4, batch_first=True)
    inp = torch.randn(3, 40, 5)
    ev = torch.rand(3, 40) < 0.3
    ev[2] = False                                     # one sequence with no events in the chunk
    h0 = torch.randn(1, 3, 4)
    out, hn = event_scan(rnn, inp, ev, h0)
    for b in range(3):
        h = h0[:, b:b + 1]
        for t in range(40):
            if ev[b, t]:
                _, h = rnn(inp[b:b + 1, t:t + 1], h)
            torch.testing.assert_close(out[b, t], h[0, 0], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(hn[:, b], h[:, 0], rtol=1e-5, atol=1e-6)


def test_event_rnn_model_chunked_equals_full():
    torch.manual_seed(0)
    m = SeqModel(ModelConfig(hidden=16, d_in=16, extra={"event_rnn": 8})).eval()
    x = _seq(b=2, t=300)
    with torch.no_grad():
        full, _ = m(x)
        st, parts = None, []
        for s in range(0, 300, 64):
            y, st = m(x[:, s:s + 64], st)
            parts.append(y)
    torch.testing.assert_close(torch.cat(parts, 1), full, rtol=1e-4, atol=1e-5)


def test_engineered_features_chunked_equal_full():
    cfg = ModelConfig(extra={"fe_xs": True, "fe_vol": True, "fe_evd": True, "fe_ext": True, "events": True})
    m = SeqModel(cfg)
    x = _seq(seed=1)
    full, _ = m.features(x, m.init_feat_state(x[:, 0]))
    assert full.shape[-1] == cfg.n_feat
    st, parts = m.init_feat_state(x[:, 0]), []
    for s in range(0, x.shape[1], 97):
        f, st = m.features(x[:, s:s + 97], st)
        parts.append(f)
    torch.testing.assert_close(torch.cat(parts, 1), full, rtol=1e-5, atol=1e-5)


def test_event_anchored_deltas():
    m = SeqModel(ModelConfig(feat_diff=False, extra={"fe_evd": True}))
    x = torch.zeros(1, 4, 112)
    x[0, 1:, 60] = 1.0                    # an i1 column moves at row 1
    x[0, 2:, 0] = 0.5                     # i0 price event at row 2
    x[0, 3, 60] = 3.0                     # i1 moves again after the event
    f, _ = m.features(x, m.init_feat_state(x[:, 0]))
    jump, delta = f[0, :, 112:134], f[0, :, 134:]
    assert jump[:, 0].tolist() == [0, 0, 0.5, 0.5]
    assert delta[:, 60 - 22].tolist() == [0, 1, 0, 2]


def test_held_noise_keeps_unchanged_rows():
    from connectome.train import held_noise
    x = _seq(b=2, t=200)
    z = held_noise(x, 0.1)
    same = x[:, 1:] == x[:, :-1]
    assert torch.equal(z[:, 1:][same], z[:, :-1][same])
    assert (z != x).float().mean() > 0.99


def test_running_extremes():
    m = SeqModel(ModelConfig(feat_diff=False, extra={"fe_ext": True}))
    x = torch.zeros(1, 4, 112)
    x[0, :, 0] = torch.tensor([0.0, 1.0, -2.0, 0.5])
    f, _ = m.features(x, m.init_feat_state(x[:, 0]))
    k = 44
    from_hi, from_lo, rng = f[0, :, 112], f[0, :, 112 + k], f[0, :, 112 + 2 * k]
    assert from_hi.tolist() == [0, 0, -3, -0.5]
    assert from_lo.tolist() == [0, 1, 0, 2.5]
    assert rng.tolist() == [0, 1, 3, 3]
