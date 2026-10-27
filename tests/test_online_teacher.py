"""Online frozen-teacher targets: same outputs as the cached files, same distillation semantics."""
import sys

import numpy as np
import pytest
import torch

from connectome import train as train_mod
from connectome.data import ROOT, WARMUP, Split, holdout_split
from connectome.model import ModelConfig, SeqModel
from connectome.moments import distillation_targets
from connectome.online_teacher import load_teacher, teacher_outputs
from connectome.train import RUNS, fit_feature_stats, main, weighted_mse
from scripts.tcn_teacher import TCN
from tests import train_harness as harness

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
LA16_CKPT = RUNS / "tcn_la16" / "best.pt"
# float16 holds bf16 outputs exactly. Same-shape passes (16 sequences, like predict) match bit for bit;
# other shapes pick other kernels, about one bf16 step apart. fp32 compute differs by ~2e-3 on average.
BF16_RTOL, BF16_ATOL, MEAN_ATOL = 2 ** -7, 2 ** -8, 1e-4


@torch.no_grad()
def test_features_are_the_head2_input():
    torch.manual_seed(3)
    model = TCN(channels=8, dilations=(1, 2), lookahead=3).eval()
    x = torch.randn(2, 40, 112)
    out, z = model(x, features=True)
    assert z.shape == (2, 40, 8)
    torch.testing.assert_close(out, model(x), rtol=0, atol=0)
    torch.testing.assert_close(model.head2(z.transpose(1, 2)).transpose(1, 2), out, rtol=0, atol=0)


def test_loaded_teacher_is_frozen_and_leaves_the_seeded_stream_alone(tmp_path):
    original = harness.save_teacher(tmp_path / "t.pt", seed=4)
    torch.manual_seed(5)
    state = torch.random.get_rng_state()
    teacher = load_teacher(tmp_path / "t.pt", "cpu")
    assert torch.equal(torch.random.get_rng_state(), state)
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
    x = torch.randn(1, 30, 112)
    with torch.no_grad():
        torch.testing.assert_close(teacher(x), original(x), rtol=0, atol=0)


def test_chunked_outputs_and_projection_match_one_pass(tmp_path):
    harness.save_teacher(tmp_path / "t.pt", seed=6)
    teacher = load_teacher(tmp_path / "t.pt", "cpu")
    x = torch.randn(5, 50, 112)
    full, z = teacher_outputs(teacher, x, chunk=5, project=lambda z: z.float())
    parts, zp = teacher_outputs(teacher, x, chunk=2, project=lambda z: z.float())
    torch.testing.assert_close(parts, full, rtol=0, atol=0)
    torch.testing.assert_close(zp, z, rtol=0, atol=0)
    assert full.dtype == torch.float32 and full.shape == (5, 50, 2) and z.shape == (5, 50, 8)
    assert teacher_outputs(teacher, x, chunk=2)[1] is None


@cuda
@pytest.mark.skipif(not (LA16_CKPT.exists() and (ROOT / "train" / "LA16.npy").exists()),
                    reason="LA16 teacher checkpoint or cached targets missing")
def test_online_la16_matches_cached_file_and_student_loss():
    dev = torch.device("cuda")
    teacher = load_teacher(LA16_CKPT, dev)
    train = Split("train", "P3", "LA16")
    tr_idx, _ = holdout_split(train.n, 400, seed=0)
    idx = tr_idx[np.linspace(0, len(tr_idx) - 1, 16).astype(int)]
    x, y, _, p, cached = (torch.from_numpy(a).to(dev) for a in train.batch(idx, with_p=True, with_t=True))
    for chunk in (16, 5):
        online, _ = teacher_outputs(teacher, x, chunk)
        err = (online - cached.float()).abs()
        print(f"online (chunk {chunk}) vs cached LA16 on 16 train sequences: max abs error {err.max().item():.3g}, "
              f"mean {err.mean().item():.2e}")
        torch.testing.assert_close(online, cached.float(), rtol=BF16_RTOL, atol=BF16_ATOL)
        assert err.mean() <= MEAN_ATOL

    torch.manual_seed(11)
    model = SeqModel(ModelConfig(hidden=32, d_in=32)).to(dev).eval()
    fit_feature_stats(model, train, idx[:4], dev)
    with torch.no_grad():
        pred = torch.cat([model(x[:, s:s + 5000])[0] for s in range(0, x.shape[1], 5000)], 1)
    rw = (p.float() + 0.05)[:, WARMUP:, None]
    for alpha, mode in ((1.0, "label"), (0.5, "label"), (1.0, "teacher"), (1.0, "uniform")):
        losses = []
        for packet in (cached, online):
            tgt, wy = distillation_targets(packet, y, alpha, mode)
            losses.append(weighted_mse(pred[:, WARMUP:], y[:, WARMUP:], rw, tgt[:, WARMUP:],
                                       None if wy is None else wy[:, WARMUP:]))
        print(f"alpha {alpha} {mode}: student loss relative difference {(losses[1] / losses[0] - 1).item():.2e}")
        torch.testing.assert_close(losses[1], losses[0], rtol=1e-5, atol=0)


@cuda
def test_online_distillation_trains_exactly_like_the_cached_file(tmp_path, monkeypatch):
    root = harness.synthetic_root(tmp_path)
    teacher = harness.save_teacher(tmp_path / "teacher.pt", seed=7)
    for split in ("train", "valid"):
        harness.write_teacher_file(teacher, root, split, "TT")
    common = ["--distill-alpha", "1.0", "--distill-weight", "teacher"]
    cached_log, cached = harness.run(monkeypatch, root, tmp_path / "runs", "cached", "--distill", "TT", *common)
    online_log, online = harness.run(monkeypatch, root, tmp_path / "runs", "online",
                                     "--online-teacher", str(tmp_path / "teacher.pt"), "--distill-online", *common)
    assert [r["train_loss"] for r in online_log] == [r["train_loss"] for r in cached_log]
    for key, value in cached["state_dict"].items():
        torch.testing.assert_close(online["state_dict"][key], value, rtol=0, atol=0)
    labels_log, _ = harness.run(monkeypatch, root, tmp_path / "runs", "labels")
    assert labels_log[0]["train_loss"] != cached_log[0]["train_loss"]


@cuda
def test_online_teacher_sees_densified_rows_and_padding_keeps_zero_weight(tmp_path, monkeypatch):
    """Density augmentation pads with y = 0 (synthetic labels are never exactly 0); uniform teacher
    weights must vanish there although the online teacher sees the padded rows."""
    root = harness.synthetic_root(tmp_path)
    harness.save_teacher(tmp_path / "teacher.pt", seed=8)
    seen = []

    def spy(pred, y, row_w=None, target=None, weight_y=None, normalizer=None):
        seen.append((y.detach().clone(), weight_y.detach().clone()))
        return weighted_mse(pred, y, row_w, target, weight_y, normalizer)

    monkeypatch.setattr(train_mod, "weighted_mse", spy)
    log, _ = harness.run(monkeypatch, root, tmp_path / "runs", "dens", "--row-weight", "0", "--dens-drop", "0.9",
                         "--online-teacher", str(tmp_path / "teacher.pt"), "--distill-online",
                         "--distill-weight", "uniform", "--distill-alpha", "1.0")
    padded = sum(int((y == 0).all(-1).sum()) for y, _ in seen)
    assert padded > 0 and all(np.isfinite(r["train_loss"]) for r in log)
    for y, wy in seen:
        pad = (y == 0).all(-1)
        assert (wy[pad] == 0).all() and (wy[~pad] == 1).all()


@pytest.mark.parametrize("options", [
    ["--distill-online"],
    ["--online-teacher", "{ckpt}", "--distill-online", "--distill", "LA16"],
    ["--online-teacher", "{ckpt}"],
    ["--online-teacher", "{missing}", "--distill-online"],
    ["--online-teacher", "{ckpt}", "--distill-online", "--teacher-chunk", "0"],
    ["--online-teacher", "{ckpt}", "--distill-online", "--distill-weight", "moments", "--distill-alpha", "1"],
    ["--hist-bins", "8", "--hist-target", "teacher"],
])
def test_online_teacher_cli_errors_before_work(options, monkeypatch, tmp_path):
    harness.save_teacher(tmp_path / "t.pt")
    options = [o.format(ckpt=tmp_path / "t.pt", missing=tmp_path / "missing.pt") for o in options]
    out = tmp_path / "not-created"
    monkeypatch.setattr(sys, "argv", ["train", "--name", str(out), *options])
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2 and not out.exists()
