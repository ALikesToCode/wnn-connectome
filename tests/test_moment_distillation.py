"""Synthetic-only checks: no full teacher fit, real-data targets, or B model scoring."""
from pathlib import Path

import numpy as np
import pytest
import torch

from connectome import data
from connectome.moments import (
    density_loss,
    density_moments,
    distillation_targets,
    histogram_packet,
    validate_distillation,
    validate_teacher_shape,
)
from connectome.objectives import gaussian_histogram, weighted_histogram_loss
from connectome.train import densify, weighted_mse
from scripts import moment_teacher as teacher


def test_symmetric_density_has_magnitude_even_when_weighted_mean_is_zero():
    probs = torch.tensor([[0., 0.5, 0.5, 0.], [0.5, 0., 0., 0.5]])
    packet = density_moments(probs)
    torch.testing.assert_close(packet, torch.tensor([0., 0., 0.5, 1.5]))
    assert not torch.equal(packet[:2].abs(), packet[2:])


@pytest.mark.parametrize("bins,index", [(4, 0), (4, 3), (5, 2), (64, 23)])
def test_point_density_decodes_midpoints(bins, index):
    probs = torch.zeros(2, bins)
    probs[:, index] = 1
    center = -2 + (index + 0.5) * 4 / bins
    torch.testing.assert_close(density_moments(probs), torch.tensor([center, center, abs(center), abs(center)]))


def test_softmax_probabilities_and_decoded_packet_are_finite():
    torch.manual_seed(31)
    logits = torch.randn(3, 7, 2, 64) * 30
    probs = logits.softmax(-1)
    torch.testing.assert_close(probs.sum(-1), torch.ones(3, 7, 2))
    packet = histogram_packet(logits)
    assert packet.shape == (3, 7, 4) and torch.isfinite(packet).all()
    assert (packet[..., :2].abs() <= 2).all()
    assert (packet[..., 2:] >= 0).all() and (packet[..., 2:] <= 2).all()
    # Gaussian smoothing and even-bin midpoint quadrature do not preserve a zero A.
    smoothed_zero = density_moments(gaussian_histogram(torch.zeros(2), 64, 0.1))
    assert (smoothed_zero[2:] > 0.07).all()
    torch.testing.assert_close(smoothed_zero[:2], torch.zeros(2), atol=1e-6, rtol=0)


@pytest.mark.parametrize("probs", [torch.ones(2, 1), torch.ones(3, 4), torch.ones(2, 4),
                                    torch.full((2, 4), float("nan")),
                                    torch.tensor([[-1., 1., 1., 0.]]).expand(2, -1)])
def test_bad_densities_are_rejected(probs):
    with pytest.raises(ValueError):
        density_moments(probs)


def test_exact_conditional_distribution_has_equal_expected_unnormalized_gradients():
    # Exact nested context, f measurable in X, row weights measurable in context,
    # and a FIXED population denominator. No estimated density or smoothing here.
    prob = torch.tensor([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]], dtype=torch.float64)
    y = torch.tensor([-2., 0., 1.], dtype=torch.float64)
    context_prob = torch.tensor([0.4, 0.6], dtype=torch.float64)
    row_w = torch.tensor([1., 0.3], dtype=torch.float64)
    a = prob @ y.abs()
    b = prob @ (y.abs() * y)
    t = b / a
    f = torch.tensor([0.2, -0.4], dtype=torch.float64, requires_grad=True)
    scale = context_prob * row_w
    normalizer = (scale * a).sum()
    true_label = (scale[:, None] * prob * y.abs() * (f[:, None] - y).square()).sum() / normalizer
    teacher_true_w = (scale[:, None] * prob * y.abs() * (f - t)[:, None].square()).sum() / normalizer
    teacher_a = (scale * a * (f - t).square()).sum() / normalizer
    grads = [torch.autograd.grad(loss, f, retain_graph=True)[0]
             for loss in (true_label, teacher_true_w, teacher_a)]
    torch.testing.assert_close(grads[0], grads[1], atol=1e-12, rtol=0)
    torch.testing.assert_close(grads[1], grads[2], atol=1e-12, rtol=0)
    assert not torch.allclose(a, t.abs())
    assert not torch.allclose(t, prob @ y)


def test_random_minibatch_normalization_breaks_exact_gradient_identity():
    # Two contexts with symmetric Y, T=0, A=1 in both. Context 0 has random
    # |Y|=0.5 or 1.5, context 1 has |Y|=1. Normalizing each batch by sum(W)
    # does not commute with expectation. Signs are irrelevant when fitting T.
    f = torch.tensor(0.4, requires_grad=True)
    pred = torch.stack([f, f * 0]).view(1, 2, 1).expand(-1, -1, 2)
    target = torch.zeros_like(pred)
    expected_loss = sum(weighted_mse(pred, torch.tensor([[[w, w], [1., 1.]]]), target=target)
                        for w in (0.5, 1.5)) / 2
    a_loss = weighted_mse(pred, torch.ones_like(pred), target=target, weight_y=torch.ones_like(pred))
    true_grad = torch.autograd.grad(expected_loss, f, retain_graph=True)[0]
    a_grad = torch.autograd.grad(a_loss, f)[0]
    assert not torch.isclose(true_grad, a_grad, atol=1e-4)


def test_row_only_density_ce_learns_zero_labels_unlike_abs_label_weighting():
    logits = torch.zeros(1, 3, 2, 16, requires_grad=True)
    y = torch.zeros(1, 3, 2)
    row_w = torch.tensor([[[1.], [0.], [0.3]]])
    legacy = weighted_histogram_loss(logits, y, row_w)
    torch.testing.assert_close(torch.autograd.grad(legacy, logits)[0], torch.zeros_like(logits))
    probs = gaussian_histogram(y, 16, 0.1)
    ce = -(probs * logits.log_softmax(-1)).sum(-1)
    want = ((ce * row_w).sum((0, 1)) / row_w.expand_as(ce).sum((0, 1))).mean()
    torch.testing.assert_close(density_loss(logits, y, row_w), want)
    initial = density_loss(logits, y, row_w).item()
    opt = torch.optim.SGD([logits], lr=5)
    for _ in range(40):
        opt.zero_grad()
        loss = density_loss(logits, y, row_w)
        loss.backward()
        assert torch.isfinite(logits.grad).all()
        torch.testing.assert_close(logits.grad[:, 1], torch.zeros_like(logits.grad[:, 1]))
        opt.step()
    assert density_loss(logits, y, row_w).item() < initial * 0.5
    assert (logits.detach()[0, 0].argmax(-1).sub(7).abs() <= 1).all()
    assert legacy.item() == 0


@pytest.mark.parametrize("mode", ["label", "teacher", "uniform"])
@pytest.mark.parametrize("alpha", [0.4, 1.0])
def test_two_and_four_channel_packets_share_the_same_targets_and_legacy_weights(mode, alpha):
    y = torch.tensor([[[0.7, -3.], [0., 0.4]]])
    t = torch.tensor([[[0.2, -0.3], [0.4, 0.5]]])
    packet = torch.cat([t, torch.full_like(t, 1.2)], -1).half()
    target2, weight2 = distillation_targets(packet[..., :2], y, alpha, mode)
    target4, weight4 = distillation_targets(packet, y, alpha, mode)
    torch.testing.assert_close(target4, target2)
    torch.testing.assert_close(target4, alpha * packet[..., :2].float() + (1 - alpha) * y.clamp(-2, 2))
    if mode == "label":
        assert weight2 is weight4 is None
    else:
        torch.testing.assert_close(weight2, weight4)
        torch.testing.assert_close(weight4, packet[..., :2].float() if mode == "teacher" else torch.ones_like(y))
    # Legacy two-channel teachers still clip out-of-range predictions.
    target, _ = distillation_targets(t * 10, y, 1, mode)
    torch.testing.assert_close(target, (t * 10).clamp(-2, 2))


def test_moment_weights_are_A_not_abs_T_or_abs_Y():
    y = torch.zeros(1, 2, 2)
    packet = torch.tensor([[[0., 0., 0.5, 1.5], [0.2, -0.1, 0.3, 0.4]]])
    target, weight = distillation_targets(packet, y, 1, "moments")
    torch.testing.assert_close(weight, packet[..., 2:])
    pred = torch.ones_like(y)
    want = ((weight * (pred - target).square()).sum((0, 1)) / weight.sum((0, 1))).mean()
    torch.testing.assert_close(weighted_mse(pred, y, target=target, weight_y=weight), want)
    assert weighted_mse(pred, y, target=target).item() == 0


@pytest.mark.parametrize("mode,teacher_name,alpha,valid_alpha", [
    ("moments", "", 1., -1.), ("teacher", "", 1., -1.), ("uniform", "", 1., -1.),
    ("moments", "MOM", 0.5, -1.), ("moments", "MOM", 1., 0.5),
    ("moments", "MOM", float("nan"), -1.), ("moments", "MOM", 1., -0.5),
])
def test_distillation_option_validation(mode, teacher_name, alpha, valid_alpha):
    with pytest.raises(ValueError):
        validate_distillation(mode, teacher_name, alpha, valid_alpha)
    validate_distillation("moments", "MOM", 1, -1)
    validate_distillation("moments", "MOM", 1, 1)


@pytest.mark.parametrize("shape", [(1, 7), (1, 7, 1), (1, 7, 3), (2, 7, 4), (1, 8, 4), (1, 7, 2, 2)])
def test_invalid_packet_shapes_are_rejected(shape):
    with pytest.raises(ValueError):
        distillation_targets(torch.zeros(shape), torch.zeros(1, 7, 2), 1)


@pytest.mark.parametrize("channels", [2, 4])
def test_nonfinite_packets_are_rejected_even_in_label_control(channels):
    for bad in (float("nan"), float("inf"), -float("inf")):
        packet = torch.zeros(1, 7, channels)
        packet[0, 3, -1] = bad
        with pytest.raises(ValueError, match="finite"):
            distillation_targets(packet, torch.zeros(1, 7, 2), 1)


@pytest.mark.parametrize("channel,value", [(0, 2.1), (1, -2.1), (2, -0.1), (3, 2.1)])
def test_out_of_range_moments_are_not_silently_clipped(channel, value):
    packet = torch.zeros(1, 7, 4)
    packet[0, 3, channel] = value
    with pytest.raises(ValueError):
        distillation_targets(packet, torch.zeros(1, 7, 2), 1)


def test_moments_require_four_channels_and_alpha_one():
    with pytest.raises(ValueError, match="four-channel"):
        validate_teacher_shape((2, 7, 2), (2, 7, 2), "moments")
    with pytest.raises(ValueError, match="alpha"):
        distillation_targets(torch.zeros(2, 7, 4), torch.zeros(2, 7, 2), 0.5, "moments")


@pytest.mark.parametrize("channels", [2, 4])
def test_split_reads_arbitrary_packet_channels_without_reader_changes(tmp_path, monkeypatch, channels):
    d = tmp_path / "train"
    d.mkdir()
    arrays = {"X": np.zeros((3, 12, 112), np.float32), "Y": np.zeros((3, 12, 2), np.float32),
                  "M": np.ones((3, 12), bool), "seq_ix": np.arange(3),
                  "MOM": np.arange(3 * 12 * channels).reshape(3, 12, channels).astype(np.float16)}
    for name, value in arrays.items():
        np.save(d / f"{name}.npy", value)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    split = data.Split("train", t_name="MOM")
    try:
        packet = split.batch(np.array([2, 0]), with_t=True)[-1]
        np.testing.assert_array_equal(packet, arrays["MOM"][[0, 2]])
        validate_teacher_shape(split.Ta.shape, split.Y.shape)
    finally:
        for arr in (split.Xa, split.Ya, split.Ma, split.Ta):
            import os
            os.close(arr.fd)


def test_density_augmentation_keeps_moments_aligned_and_padding_weightless():
    torch.manual_seed(32)
    x = torch.zeros(2, 180, 112)
    x[..., 22] = torch.arange(180) + 1  # marker outside i0 event columns
    y = torch.ones(2, 180, 2)
    y[:, ::3] = 0  # Real zero labels still have positive moment weights.
    packet = torch.zeros(2, 180, 4)
    packet[..., :2] = torch.sin(x[..., 22:23])
    packet[..., 2:] = x[..., 22:23] / 200 + 0.1
    target, weights = distillation_targets(packet, y, 1, "moments")
    row_w = x[..., 22] / 180
    xo, yo, (rw, to, wo) = densify(x, y, [row_w, target, weights], 1)
    kept = wo.sum(-1) > 0
    assert (~kept).any()
    for b in range(2):
        idx = xo[b, kept[b], 22].long() - 1
        torch.testing.assert_close(to[b, kept[b]], target[b, idx])
        torch.testing.assert_close(wo[b, kept[b]], weights[b, idx])
        torch.testing.assert_close(rw[b, kept[b]], row_w[b, idx])
        torch.testing.assert_close(yo[b, kept[b]], y[b, idx])
    for padded in (yo, to, wo):
        torch.testing.assert_close(padded[~kept], torch.zeros_like(padded[~kept]))
    torch.testing.assert_close(rw[~kept], torch.zeros_like(rw[~kept]))
    assert ((yo.sum(-1) == 0) & kept).any()
    assert weighted_mse(torch.ones_like(yo), yo, rw[..., None], to, wo) > 0


@pytest.mark.parametrize("lookahead", [0, 4, 16])
@torch.no_grad()
def test_density_teacher_future_dependency_is_bounded(lookahead):
    torch.manual_seed(33)
    model = teacher.MomentTCN(channels=4, dilations=(1, 2), hist_bins=8, lookahead=lookahead).eval()
    x = torch.randn(2, 64, 112)
    expected = model(x)
    assert expected.shape == (2, 64, 2, 8)
    cut = 23
    changed = x.clone()
    changed[:, cut + lookahead:] += torch.randn_like(changed[:, cut + lookahead:]) * 5
    torch.testing.assert_close(model(changed)[:, :cut], expected[:, :cut], atol=1e-7, rtol=0)
    if lookahead:
        changed = x.clone()
        changed[:, cut:cut + lookahead] += 5 * torch.randn_like(changed[:, cut:cut + lookahead])
        assert (model(changed)[:, :cut] - expected[:, :cut]).abs().max() > 1e-6
    else:
        torch.testing.assert_close(model(x[:, :cut]), expected[:, :cut], atol=1e-7, rtol=0)
    with pytest.raises(ValueError, match="sequence length"):
        teacher.MomentTCN(channels=4, dilations=(1,), lookahead=65)(x)


def saved_teacher(tmp_path):
    cfg = dict(teacher.DEFAULT_CONFIG, channels=4, levels=2, hist_bins=8, hist_sigma=0.17, lookahead=3)
    model = teacher.make_model(cfg)
    model.feat_mean.fill_(0.2)
    model.feat_std.fill_(1.3)
    path = tmp_path / "best.pt"
    ck = {"format": teacher.FORMAT, "config": cfg, "state_dict": model.state_dict(),
              "provenance": {"args": dict(teacher.TRAIN_DEFAULTS)}}
    torch.save(ck, path)
    return path, model, ck


def test_write_only_reconstructs_nondefault_config_and_normalization(tmp_path):
    path, model, ck = saved_teacher(tmp_path)
    args = teacher.parser().parse_args(["--name", "tiny", "--epochs", "0", "--write-teacher", "MOM"])
    reloaded, actual = teacher.load_checkpoint(path, args)
    assert actual["config"] == ck["config"]
    x = torch.randn(1, 20, 112)
    torch.testing.assert_close(reloaded(x), model(x), atol=0, rtol=0)


@pytest.mark.parametrize("flag,value", [("--hist-bins", "64"), ("--hist-sigma", "0.1"),
                                         ("--lookahead", "16"), ("--channels", "8"),
                                         ("--levels", "3"), ("--p-name", "P"), ("--seed", "1")])
def test_write_only_refuses_incompatible_explicit_options(tmp_path, flag, value):
    path, _, _ = saved_teacher(tmp_path)
    args = teacher.parser().parse_args(["--name", "tiny", flag, value])
    with pytest.raises(ValueError, match="disagrees"):
        teacher.load_checkpoint(path, args)


def test_write_only_refuses_legacy_or_malformed_checkpoint(tmp_path):
    path, _, ck = saved_teacher(tmp_path)
    args = teacher.parser().parse_args(["--name", "tiny"])
    ck["format"] = "point-teacher"
    torch.save(ck, path)
    with pytest.raises(ValueError, match="compatible"):
        teacher.load_checkpoint(path, args)
    ck["format"] = teacher.FORMAT
    ck["config"]["hist_bins"] = 16  # Head shape no longer agrees with saved weights.
    torch.save(ck, path)
    with pytest.raises(RuntimeError, match="size mismatch"):
        teacher.load_checkpoint(path, args)


class TinySplit:
    def __init__(self, n=3, steps=120):
        rng = np.random.default_rng(34)
        self.n = n
        self.X = rng.normal(size=(n, steps, 112)).astype(np.float32)
        self.Y = rng.normal(size=(n, steps, 2)).astype(np.float32)
        self.M = rng.random((n, steps)) > 0.3
        self.released = []


class TinyPrefetcher:
    """CPU stand-in that overwrites reused storage and tracks final-batch recycling."""
    def __init__(self, split, batches, with_p=False, reuse=False):
        assert reuse and not with_p
        self.split, self.batches = split, batches

    def __iter__(self):
        buffers = {}
        for idx in self.batches:
            if len(idx) not in buffers:
                buffers[len(idx)] = torch.empty_like(torch.from_numpy(self.split.X[idx]))
            x = buffers[len(idx)]
            x.copy_(torch.from_numpy(self.split.X[idx]))
            yield x, torch.from_numpy(self.split.Y[idx]), torch.from_numpy(self.split.M[idx])
            self.split.released.append(idx.copy())


def test_packet_publication_streams_valid_first_and_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(teacher, "Prefetcher", TinyPrefetcher)
    train, valid = TinySplit(), TinySplit(2)
    for name in ("train", "valid"):
        (tmp_path / name).mkdir()
    model = teacher.MomentTCN(channels=4, dilations=(1,), hist_bins=8, lookahead=3)
    published = []
    real_link = teacher.os.link

    def link(src, dest):
        published.append(Path(dest).parent.name)
        if Path(dest).parent.name == "train":
            assert (tmp_path / "valid/MOM.npy").exists()
        real_link(src, dest)

    monkeypatch.setattr(teacher.os, "link", link)
    teacher.write_teacher(model, train, valid, "MOM", torch.device("cpu"), batch=1, root=tmp_path)
    assert published == ["valid", "train"]
    for name, split in (("valid", valid), ("train", train)):
        path = tmp_path / name / "MOM.npy"
        p = np.load(path)
        assert p.dtype == np.float16 and p.shape == (split.n, 120, 4)
        expected = np.empty_like(p)
        with torch.no_grad():
            for i in range(split.n):
                expected[i:i + 1] = histogram_packet(model(torch.from_numpy(split.X[i:i + 1]))).numpy().astype(np.float16)
        np.testing.assert_array_equal(p, expected)
        assert len(split.released) == split.n
    original = (tmp_path / "train/MOM.npy").read_bytes()
    with pytest.raises(FileExistsError):
        teacher.write_teacher(model, train, valid, "MOM", torch.device("cpu"), root=tmp_path)
    assert (tmp_path / "train/MOM.npy").read_bytes() == original
    assert not list(tmp_path.rglob(".moment-*"))
    # An existing train packet is caught before creating a new valid packet.
    np.save(tmp_path / "train/OTHER.npy", np.zeros(1))
    with pytest.raises(FileExistsError):
        teacher.write_teacher(model, train, valid, "OTHER", torch.device("cpu"), root=tmp_path)
    assert not (tmp_path / "valid/OTHER.npy").exists()


def test_publication_race_does_not_overwrite_and_drains_prefetcher(tmp_path, monkeypatch):
    monkeypatch.setattr(teacher, "Prefetcher", TinyPrefetcher)
    for name in ("train", "valid"):
        (tmp_path / name).mkdir()
    split = TinySplit()
    model = teacher.MomentTCN(channels=4, dilations=(1,), hist_bins=8, lookahead=3)
    real_link = teacher.os.link

    def racing_link(src, dest):
        Path(dest).write_bytes(b"another writer")
        real_link(src, dest)

    monkeypatch.setattr(teacher.os, "link", racing_link)
    with pytest.raises(FileExistsError):
        teacher.write_teacher(model, split, split, "MOM", torch.device("cpu"), batch=1, root=tmp_path)
    assert (tmp_path / "valid/MOM.npy").read_bytes() == b"another writer"
    assert not (tmp_path / "train/MOM.npy").exists()
    assert not list(tmp_path.rglob(".moment-*"))
    assert len(split.released) == split.n


def test_prediction_failure_cleans_temp_and_drains_all_pinned_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(teacher, "Prefetcher", TinyPrefetcher)
    split = TinySplit()

    class Broken(torch.nn.Module):
        def forward(self, x):
            raise RuntimeError("synthetic consumer failure")

    model = Broken().train()
    with (pytest.raises(RuntimeError, match="synthetic"),
          teacher.prediction_file(model, split, tmp_path, torch.device("cpu"), batch=1)):
        pytest.fail("must not yield an incomplete packet")
    assert len(split.released) == split.n
    assert not list(tmp_path.iterdir())
    assert model.training


def test_teacher_validation_scores_only_mean_channels_with_competition_masks(tmp_path, monkeypatch):
    monkeypatch.setattr(teacher, "Prefetcher", TinyPrefetcher)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    split = TinySplit()
    model = teacher.MomentTCN(channels=4, dilations=(1,), hist_bins=8, lookahead=3)
    actual = teacher.evaluate(model, split, tmp_path, torch.device("cpu"), batch=1)
    from connectome.metric import weighted_pearson
    p = np.empty_like(split.Y)
    with torch.no_grad():
        for i in range(split.n):
            p[i:i + 1] = histogram_packet(model(torch.from_numpy(split.X[i:i + 1]))).half().float().numpy()[..., :2]
    mask = split.M.copy()
    mask[:, :data.WARMUP] = False
    expected = np.mean([weighted_pearson(split.Y[..., k][mask], p[..., k][mask]) for k in range(2)])
    assert abs(actual["wp_mask"] - expected) < 1e-7
    assert not list(tmp_path.iterdir())


def test_cli_rejects_bad_modes_before_cuda_or_data(monkeypatch, tmp_path):
    import sys

    from connectome import train
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a: pytest.fail("CUDA must not start"))
    for flags in (["--distill-weight", "moments"],
                  ["--distill", "MOM", "--distill-weight", "moments", "--distill-alpha", "0.5"],
                  ["--distill", "MOM", "--distill-weight", "moments", "--distill-alpha", "1", "--loss", "corr"]):
        monkeypatch.setattr(sys, "argv", ["train", "--name", "unused", "--mem-frac", "0.1", *flags])
        with pytest.raises(SystemExit) as e:
            train.main()
        assert e.value.code == 2
    monkeypatch.setattr(teacher, "RUNS", tmp_path)
    for flags in (["--epochs", "0"], ["--hist-bins", "1"], ["--lookahead", "-1"],
                  ["--hist-sigma", "nan"], ["--name", "../escape"]):
        with pytest.raises(SystemExit) as e:
            teacher.main(["--name", "unused", *flags])
        assert e.value.code == 2
    (tmp_path / "existing").mkdir()
    with pytest.raises(SystemExit) as e:
        teacher.main(["--name", "existing", "--epochs", "1"])
    assert e.value.code == 2
