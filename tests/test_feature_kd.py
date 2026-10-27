"""Hidden-feature distillation through a training-only head that never enters SeqModel or an export."""
import json
import sys

import numpy as np
import pytest
import torch

from connectome.data import ROOT, WARMUP, Split, holdout_split
from connectome.export import export_submission
from connectome.feature_kd import (
    FeatureKD,
    fit_feature_kd,
    fit_whitened_pca,
    row_weighted_mse,
)
from connectome.model import ModelConfig, SeqModel
from connectome.online_teacher import load_teacher, teacher_outputs
from connectome.train import RUNS, main
from tests import train_harness as harness

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
LA16_CKPT = RUNS / "tcn_la16" / "best.pt"


def correlated_rows(seed=21, n=6000, c=12):
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(c, c, generator=g, dtype=torch.float64) * torch.logspace(0, -2, c, dtype=torch.float64)
    return 3.0 + torch.randn(n, c, generator=g, dtype=torch.float64) @ mix.T


def test_whitening_gives_identity_covariance_on_fit_rows():
    f = correlated_rows()
    mean, basis, explained = fit_whitened_pca(f.split(2500), 5)
    z = (f - mean) @ basis
    torch.testing.assert_close(z.mean(0), torch.zeros(5, dtype=torch.float64), rtol=0, atol=1e-9)
    torch.testing.assert_close(z.T @ z / len(z), torch.eye(5, dtype=torch.float64), rtol=0, atol=1e-9)
    lam = torch.linalg.eigvalsh(torch.cov(f.T, correction=0)).flip(0)
    torch.testing.assert_close(1 / basis.square().sum(0), lam[:5], rtol=1e-9, atol=0)  # leading first
    assert explained == pytest.approx(float(lam[:5].sum() / lam.sum()), rel=1e-9)
    kd = FeatureKD(4, mean, basis)
    zf = kd.project(f.float())
    assert zf.dtype == torch.float32
    torch.testing.assert_close(zf.T @ zf / len(zf), torch.eye(5), rtol=0, atol=1e-3)


@cuda
@pytest.mark.skipif(not (LA16_CKPT.exists() and (ROOT / "train" / "X.npy").exists()), reason="LA16 teacher missing")
def test_whitening_of_real_teacher_features():
    dev = torch.device("cuda")
    teacher = load_teacher(LA16_CKPT, dev)
    train = Split("train", "P3")
    idx = holdout_split(train.n, 400, seed=0)[0][:4]
    kd, explained = fit_feature_kd(teacher, train, idx, 32, 128, dev)
    x = torch.from_numpy(train.batch(idx)[0]).to(dev)
    _, z = teacher_outputs(teacher, x, project=kd.project)
    z = z[:, WARMUP:].flatten(0, 1).double()
    cov = torch.cov(z.T, correction=0)
    print(f"LA16 features, 4 sequences: 32 components explain {explained:.3f}; "
          f"max |cov - I| {(cov - torch.eye(32, device=dev, dtype=torch.float64)).abs().max().item():.2e}")
    torch.testing.assert_close(cov, torch.eye(32, device=dev, dtype=torch.float64), rtol=0, atol=1e-4)
    assert z.mean(0).abs().max() < 1e-4 and 0 < explained <= 1


@pytest.mark.parametrize("k", [0, 13, 9])
def test_too_many_components_are_rejected(k):
    f = correlated_rows()
    f[:, :4] = 1.5  # rank 8
    with pytest.raises(ValueError, match="well-conditioned"):
        fit_whitened_pca([f], k)


def test_row_weighted_mse_averages_components():
    pred, target = torch.randn(2, 5, 3), torch.randn(2, 5, 3)
    w = torch.rand(2, 5, 1)
    expected = torch.stack([(w[..., 0] * (pred[..., k] - target[..., k]) ** 2).sum() / w.sum() for k in range(3)])
    torch.testing.assert_close(row_weighted_mse(pred, target, w), expected.mean())


def attached(rnn="gru", residual=False):
    torch.manual_seed(22)
    model = SeqModel(ModelConfig(rnn=rnn, hidden=8, d_in=8, layers=2, residual=residual))
    keys = set(model.state_dict())
    kd = FeatureKD(8, torch.zeros(6), torch.randn(6, 3))
    kd.attach(model)
    return model, kd, keys


def test_head_stays_out_of_seqmodel_state_and_export(tmp_path):
    model, kd, keys = attached()
    model.train()
    model(torch.randn(2, 30, 112))
    assert kd.top.shape == (2, 30, 8)
    assert set(model.state_dict()) == keys
    assert not {id(p) for p in kd.parameters()} & {id(p) for p in model.parameters()}
    fresh = SeqModel(ModelConfig(hidden=8, d_in=8, layers=2))
    fresh.load_state_dict(model.state_dict(), strict=True)
    model.eval()
    model(torch.randn(2, 30, 112))
    assert kd.top is None
    out = export_submission([model], [1.0], tmp_path / "sub")
    assert json.loads((out / "config.json").read_text())["models"]


@pytest.mark.parametrize("rnn,residual", [("gru", False), ("lstm", True), ("mingru", False)])
def test_feature_loss_reaches_recurrent_weights(rnn, residual):
    model, kd, _ = attached(rnn, residual)
    model.train()
    model(torch.randn(2, 30, 112))
    w = torch.ones(2, 25, 1)
    w[:, :10] = 0
    kd.loss(torch.randn(2, 25, 3), w, lo=5).backward()
    for name, prm in model.named_parameters():
        if name.startswith(("rnns.", "inp.")):
            assert prm.grad is not None and prm.grad.abs().sum() > 0, name
        else:
            assert prm.grad is None, name
    assert all(p.grad.abs().sum() > 0 for p in kd.head.parameters())
    assert not kd.mean.requires_grad and not kd.basis.requires_grad


@cuda
def test_zero_weight_reproduces_online_run_and_checkpoints_load_strictly(tmp_path, monkeypatch):
    root = harness.synthetic_root(tmp_path)
    ckpt = tmp_path / "teacher.pt"
    harness.save_teacher(ckpt, seed=9)
    runs = tmp_path / "runs"
    base = ["--online-teacher", str(ckpt), "--distill-online", "--distill-alpha", "1.0"]
    plain_log, plain = harness.run(monkeypatch, root, runs, "plain", *base)
    zero_log, zero = harness.run(monkeypatch, root, runs, "zero", *base, "--feat-kd-dim", "4",
                                 "--feat-kd-weight", "0")
    assert [r["train_loss"] for r in zero_log] == [r["train_loss"] for r in plain_log]
    for key, value in plain["state_dict"].items():
        torch.testing.assert_close(zero["state_dict"][key], value, rtol=0, atol=0)

    # positive weight, labels only, uniform KD rows (no P), density padding
    kd_log, kd = harness.run(monkeypatch, root, runs, "kd", "--online-teacher", str(ckpt), "--feat-kd-dim", "4",
                             "--feat-kd-weight", "0.5", "--row-weight", "0", "--dens-drop", "0.5")
    assert all(np.isfinite([r["train_loss"], r["feat_kd_loss"]]).all() and r["feat_kd_loss"] > 0 for r in kd_log)
    assert "feat_kd_loss" not in plain_log[0]
    assert set(kd["feat_kd"]["state_dict"]) == {"mean", "basis", "head.weight", "head.bias"}
    meta = json.loads((runs / "kd" / "meta.json").read_text())
    assert 0 < meta["feat_kd_explained"] <= 1
    for name in ("last.pt", "best.pt"):
        ck = torch.load(runs / "kd" / name, map_location="cpu", weights_only=True)
        model = SeqModel(ModelConfig.from_json(ck["config"]))
        model.load_state_dict(ck["state_dict"], strict=True)
        export_submission([model], [1.0], tmp_path / f"sub-{name}")


@pytest.mark.parametrize("options", [
    ["--feat-kd-dim", "4", "--feat-kd-weight", "1"],
    ["--online-teacher", "{ckpt}", "--feat-kd-dim", "4"],
    ["--online-teacher", "{ckpt}", "--distill-online", "--feat-kd-weight", "1"],
    ["--online-teacher", "{ckpt}", "--feat-kd-dim", "4", "--feat-kd-weight", "-1"],
    ["--online-teacher", "{ckpt}", "--feat-kd-dim", "4", "--feat-kd-weight", "nan"],
    ["--online-teacher", "{ckpt}", "--distill-online", "--feat-kd-dim", "-1", "--feat-kd-weight", "1"],
    ["--online-teacher", "{ckpt}", "--feat-kd-dim", "4", "--feat-kd-weight", "1", "--rnn", "mingru",
     "--micro-batch", "2"],
    ["--online-teacher", "{ckpt}", "--feat-kd-dim", "4", "--feat-kd-weight", "1", "--hist-bins", "8"],
    ["--online-teacher", "{ckpt}", "--feat-kd-dim", "4", "--feat-kd-weight", "1", "--hist-bins", "8",
     "--hist-readout", "--loss", "histogram"],
])
def test_feature_kd_cli_errors_before_work(options, monkeypatch, tmp_path):
    harness.save_teacher(tmp_path / "t.pt")
    options = [o.format(ckpt=tmp_path / "t.pt") for o in options]
    out = tmp_path / "not-created"
    monkeypatch.setattr(sys, "argv", ["train", "--name", str(out), *options])
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2 and not out.exists()


@cuda
def test_more_components_than_teacher_features_fails_before_work(monkeypatch, tmp_path):
    harness.save_teacher(tmp_path / "t.pt", channels=8)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", torch.backends.cuda.matmul.allow_tf32)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32)
    out = tmp_path / "not-created"
    monkeypatch.setattr(sys, "argv", ["train", "--name", str(out), "--online-teacher", str(tmp_path / "t.pt"),
                                      "--feat-kd-dim", "9", "--feat-kd-weight", "1"])
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2 and not out.exists()
