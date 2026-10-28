import json
import sys

import numpy as np
import pytest
import torch

from connectome.export import export_submission
from connectome.lattice import SUPPORT, lattice_index, lattice_loss
from connectome.mixup import LATTICE_Q
from connectome.model import ModelConfig, SeqModel
from connectome.train import main
from tests import train_harness as harness


def heads(mode, width=5, seed=0):
    torch.manual_seed(seed)
    return torch.nn.ModuleList([torch.nn.Linear(width, s * s if mode == "joint" else 2 * s) for s in SUPPORT])


def batch(seed=1):
    rng = np.random.default_rng(seed)
    classes = np.array([3, 0, 3, 1])
    k = rng.integers(-5, 6, size=(4, 7, 2))
    y = torch.from_numpy((k * LATTICE_Q[classes][:, None, None]).astype(np.float32))
    u = torch.from_numpy(rng.normal(size=(4, 7, 5)).astype(np.float32))
    rw = torch.from_numpy(rng.random((4, 7, 1)).astype(np.float32))
    return u, y, torch.from_numpy(classes), rw


def test_joint_loss_matches_manual_weighted_cross_entropy():
    h = heads("joint")
    u, y, classes, rw = batch()
    num = den = 0.0
    for b in range(4):
        cls = int(classes[b])
        s = SUPPORT[cls]
        idx = lattice_index(y[b], float(LATTICE_Q[cls]))
        logp = torch.log_softmax(h[cls](u[b]), -1)
        w = y[b].clamp(-2, 2).abs().mean(-1) * rw[b, :, 0]
        num += (w * -logp[torch.arange(7), idx[:, 0] * s + idx[:, 1]]).sum()
        den += w.sum()
    torch.testing.assert_close(lattice_loss(h, "joint", u, y, classes, rw), num / den)


def test_independent_loss_is_the_same_pair_likelihood_under_a_product_model():
    h = heads("independent")
    u, y, classes, rw = batch()
    num = den = 0.0
    for b in range(4):
        cls = int(classes[b])
        s = SUPPORT[cls]
        idx = lattice_index(y[b], float(LATTICE_Q[cls]))
        logits = h[cls](u[b])
        nll = sum(-torch.log_softmax(logits[:, t * s:(t + 1) * s], -1)[torch.arange(7), idx[:, t]] for t in range(2))
        w = y[b].clamp(-2, 2).abs().mean(-1) * rw[b, :, 0]
        num += (w * nll).sum()
        den += w.sum()
    torch.testing.assert_close(lattice_loss(h, "independent", u, y, classes, rw), num / den)
    # a joint head holding the outer sum of the two marginal logits is that same product model
    joint = heads("joint")
    with torch.no_grad():
        for cls, s in enumerate(SUPPORT):
            w0, w1 = h[cls].weight[:s], h[cls].weight[s:]
            b0, b1 = h[cls].bias[:s], h[cls].bias[s:]
            joint[cls].weight.copy_((w0[:, None] + w1[None]).reshape(s * s, -1))
            joint[cls].bias.copy_((b0[:, None] + b1[None]).reshape(-1))
    torch.testing.assert_close(lattice_loss(joint, "joint", u, y, classes, rw),
                               lattice_loss(h, "independent", u, y, classes, rw))


@pytest.mark.parametrize("mode", ["joint", "independent"])
def test_zero_labels_carry_no_gradient_and_row_scale_cancels(mode):
    h = heads(mode)
    u, y, classes, rw = batch()
    y[:, 3] = 0
    u = u.requires_grad_()
    loss = lattice_loss(h, mode, u, y, classes, rw)
    loss.backward()
    assert u.grad[:, 3].abs().max() == 0 and u.grad.abs().sum() > 0
    torch.testing.assert_close(lattice_loss(h, mode, u, y, classes, 7 * rw), loss)
    # absent classes leave their heads untouched
    assert h[2].weight.grad is None and h[3].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("bad", [[3, 0, -1, 1], [3, 0, 4, 1], [3, 0, 3]])
def test_unknown_classes_and_bad_modes_are_rejected(bad):
    u, y, _, rw = batch()
    with pytest.raises(ValueError, match="class"):
        lattice_loss(heads("joint"), "joint", u, y, torch.tensor(bad), rw)
    with pytest.raises(ValueError, match="mode"):
        lattice_loss(heads("joint"), "marginal", u, y, torch.tensor([3, 0, 3, 1]), rw)


def x_inputs():
    torch.manual_seed(5)
    return torch.randn(2, 30, 112)


@pytest.mark.parametrize("mode", ["joint", "independent"])
def test_heads_are_training_only_and_the_predictor_is_unchanged(mode, tmp_path):
    torch.manual_seed(2)
    plain = SeqModel(ModelConfig(hidden=8, d_in=8))
    lat = SeqModel(ModelConfig(hidden=8, d_in=8, extra={"lattice_aux": mode}))
    missing, unexpected = lat.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("lattice_heads.") for k in missing)
    assert [m.out_features for m in lat.lattice_heads] == [s * s if mode == "joint" else 2 * s for s in SUPPORT]
    lat.eval(), plain.eval()
    torch.testing.assert_close(lat(x_inputs())[0], plain(x_inputs())[0], atol=0, rtol=0)
    assert lat.lattice_feat is None
    lat.train()
    lat(x_inputs())
    assert lat.lattice_feat.shape == (2, 30, 8)
    a = export_submission([plain], [1.0], tmp_path / "plain")
    b = export_submission([lat.eval()], [1.0], tmp_path / "lattice")
    for name in ("model.npz", "connectome_engine.py", "solution.py"):
        assert (a / name).read_bytes() == (b / name).read_bytes()
    # the exported configuration differs only by its recorded training provenance
    ca, cb = json.loads((a / "config.json").read_text()), json.loads((b / "config.json").read_text())
    assert cb["models"][0].pop("extra") == {"lattice_aux": mode} and ca["models"][0].pop("extra") == {}
    assert ca == cb


def test_invalid_model_mode_is_rejected():
    with pytest.raises(ValueError, match="lattice_aux"):
        ModelConfig(hidden=8, d_in=8, extra={"lattice_aux": "marginal"})


@pytest.mark.parametrize("options", [["--lattice-aux", "joint", "--lattice-weight", "0"],
                                      ["--lattice-aux", "joint", "--lattice-weight", "nan"],
                                      ["--lattice-aux", "joint", "--seq-mixup"],
                                      ["--lattice-aux", "independent", "--dens-drop", "0.2"],
                                      ["--lattice-aux", "joint", "--loss", "histogram", "--hist-bins", "8",
                                       "--hist-readout"],
                                      ["--lattice-aux", "pairs"]])
def test_unsupported_cli_modes_fail_before_writing(tmp_path, monkeypatch, options):
    out = tmp_path / "not-created"
    monkeypatch.setattr(sys, "argv", ["train", "--name", str(out), *options])
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2 and not out.exists()


def lattice_root(tmp_path):
    root = harness.synthetic_root(tmp_path)
    rng = np.random.default_rng(9)
    for name, n in (("train", 8), ("valid", 3)):
        q = LATTICE_Q[np.arange(n) % 4]
        k = rng.integers(-4, 5, size=(n, harness.T_SYN, 2))
        k[:, 0] = 1  # every sequence has a nonzero label, so its lattice is identifiable
        np.save(root / name / "Y.npy", (k * q[:, None, None]).astype(np.float32))
    return root


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("mode", ["joint", "independent"])
def test_training_fine_tune_and_export_integration(mode, tmp_path, monkeypatch):
    root = lattice_root(tmp_path)
    runs = tmp_path / "runs"
    logs, ck = harness.run(monkeypatch, root, runs, mode, "--lattice-aux", mode)
    assert len(logs) == 2 and all(np.isfinite(r["train_loss"]) and r["train_loss"] > 0 for r in logs)
    cfg = ModelConfig.from_json(ck["config"])
    assert cfg.extra["lattice_aux"] == mode
    trained = SeqModel(cfg)
    trained.load_state_dict(ck["state_dict"], strict=True)
    # a plain fine-tune from the lattice base drops only the training-only heads
    _, ck2 = harness.run(monkeypatch, root, runs, mode + "_ft", "--init", str(runs / mode / "last.pt"),
                             "--train-on-valid", "all", "--no-train-data", "--epochs", "1")
    assert "lattice_aux" not in ModelConfig.from_json(ck2["config"]).extra
    assert not any(k.startswith("lattice_heads.") for k in ck2["state_dict"])
    meta = json.loads((runs / mode / "meta.json").read_text())
    assert meta["args"]["lattice_aux"] == mode


def test_weighted_sign_auc_matches_brute_force_with_ties():
    from scripts.lattice_eval import tail_auc, weighted_auc

    rng = np.random.default_rng(4)
    score = rng.integers(0, 6, 40).astype(float)
    positive = rng.random(40) < .4
    weight = rng.random(40)
    num = sum(weight[i] * weight[j] * ((score[i] > score[j]) + .5 * (score[i] == score[j]))
              for i in np.flatnonzero(positive) for j in np.flatnonzero(~positive))
    assert weighted_auc(score, positive, weight) == pytest.approx(num / (weight[positive].sum() * weight[~positive].sum()))
    q = float(LATTICE_Q[3])
    y = np.array([[[2 * q, -q]], [[-3 * q, 3 * q]], [[q, -9 * q]], [[-2 * q, 0]]], dtype=np.float32).reshape(1, 4, 2)
    p = np.array([[[.5, 0], [-.2, .1], [9, -.4], [.1, 0]]], dtype=np.float32)
    mask = np.array([[True, True, True, False]])
    # target 0 tail rows: +2q (p .5) and -3q (p -.2); target 1: +3q (p .1) and -9q (p -.4)
    assert tail_auc(p, y, mask, q) == [1.0, 1.0]
