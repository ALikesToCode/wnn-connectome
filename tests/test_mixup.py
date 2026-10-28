"""Sequence-coherent same-class pairing and exact target-weighted vicinal gradients."""
import json
import sys

import numpy as np
import pytest
import torch

from connectome import train
from connectome.mixup import (
    LATTICE_Q,
    SequenceMixup,
    lattice_classes,
    mix_sequences,
    mixup_mse,
)
from connectome.model import ModelConfig, SeqModel
from tests import train_harness as harness

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def test_lattice_classes_use_only_requested_sequences_and_both_unclipped_targets():
    y = np.zeros((5, 20, 2), dtype=np.float32)
    for cls, q in enumerate(LATTICE_Q):
        y[cls, :, 0] = -4 * q
        y[cls, 11, 1] = q  # minimum across both targets, independent of row mask
    first = lattice_classes(y, [3, 0, 2, 1])
    np.testing.assert_array_equal(first, [0, 1, 2, 3, -1])
    y[4] = np.nan
    np.testing.assert_array_equal(lattice_classes(y, [2, 1, 3, 0]), first)
    with pytest.raises(ValueError, match="finite, nonzero"):
        lattice_classes(y, [4])
    with pytest.raises(ValueError, match="finite, nonzero"):
        lattice_classes(np.zeros_like(y), [0])


def test_gate_is_30_percent_pairs_same_class_and_one_lambda_per_pair():
    classes = np.array([0, 1, 0, 1, 2, 3, 0, 3, 1, 1])
    a, b = SequenceMixup(17), SequenceMixup(17)
    selected = 0
    draws = []
    for _ in range(2000):
        plan, repeat = a.plan(classes), b.plan(classes)
        if plan is None:
            assert repeat is None
            continue
        selected += 1
        partner, lam = plan
        np.testing.assert_array_equal(partner, repeat[0])
        np.testing.assert_array_equal(lam, repeat[1])
        np.testing.assert_array_equal(classes[partner], classes)
        np.testing.assert_array_equal(partner[partner], np.arange(len(classes)))
        np.testing.assert_array_equal(lam[partner], lam)
        assert partner[4] == 4 and lam[4] == 1  # singleton
        assert np.all((lam >= 0) & (lam <= 1))
        draws.extend(lam[np.arange(len(classes)) < partner])
    assert .27 < selected / 2000 < .33
    assert np.mean(draws) == pytest.approx(.5, abs=.03)
    assert np.var(draws) == pytest.approx(1 / 5.6, abs=.02)  # Beta(.2,.2)
    with pytest.raises(ValueError, match="known train lattice"):
        a.plan([0, -1])


@pytest.mark.parametrize("use_teacher", [False, True])
@pytest.mark.parametrize("use_row", [False, True])
def test_mixed_targets_weights_and_gradient_identity_over_whole_effective_batch(use_teacher, use_row):
    torch.manual_seed(41)
    x = torch.randn(6, 180, 112, dtype=torch.float64)
    y = torch.randn(6, 180, 2, dtype=torch.float64) * 3
    y[:, 20:25, 0] = 0
    y[..., 1] *= .01  # strongly unequal target-wise mass
    y[0:2, 40:45] = 0
    configured = .5 * torch.randn_like(y) + .5 * y.clamp(-2, 2) if use_teacher else None
    row = torch.rand(6, 180, 1, dtype=torch.float64) ** 3 if use_row else None
    partner = np.array([1, 0, 3, 2, 5, 4])
    lambdas = np.array([.2, .2, .6, .6, .95, .95])
    lam = torch.from_numpy(lambdas)[:, None, None]
    xm, target, weight = mix_sequences(x, y, configured, row, partner, lambdas)
    v = y.clamp(-2, 2) if configured is None else configured
    w = y.clamp(-2, 2).abs() * (1 if row is None else row)
    torch.testing.assert_close(xm, lam * x + (1 - lam) * x[partner], rtol=0, atol=0)
    torch.testing.assert_close(weight, lam * w + (1 - lam) * w[partner], rtol=0, atol=0)
    torch.testing.assert_close(weight.sum((0, 1)), w.sum((0, 1)), rtol=1e-14, atol=1e-12)
    assert (target[weight == 0] == 0).all()
    # Compare the two original losses at the SAME mixed prediction. The scalar
    # losses differ by a constant; their gradients (and Hessians) are identical.
    pred = torch.randn_like(y, requires_grad=True)
    expected = ((lam * w * (pred - v).square() + (1 - lam) * w[partner] * (pred - v[partner]).square()
                 ).sum((0, 1)) / weight.sum((0, 1))).mean()
    loss = mixup_mse(pred, target, weight)
    grad = torch.autograd.grad(loss, pred, create_graph=True)[0]
    want = torch.autograd.grad(expected, pred, create_graph=True)[0]
    torch.testing.assert_close(grad, want, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(torch.autograd.grad(grad.sum(), pred)[0],
                               torch.autograd.grad(want.sum(), pred)[0], rtol=1e-12, atol=1e-14)
    # Whole effective-batch denominators, rather than independently normalized pairs.
    shared = weight.sum((0, 1))
    pieces = sum(mixup_mse(pred[i:i + 2], target[i:i + 2], weight[i:i + 2], shared)
                 for i in range(0, 6, 2))
    torch.testing.assert_close(pieces, loss, rtol=1e-14, atol=1e-14)
    wrong = torch.stack([mixup_mse(pred[i:i + 2], target[i:i + 2], weight[i:i + 2])
                          for i in range(0, 6, 2)]).mean()
    assert not torch.isclose(wrong, loss, rtol=1e-5, atol=1e-7)


def test_zero_weight_targets_remain_finite():
    pred = torch.randn(2, 140, 2, requires_grad=True)
    _, target, weight = mix_sequences(torch.randn(2, 140, 112), torch.zeros_like(pred),
                                      torch.randn_like(pred), None, [1, 0], [.3, .3])
    loss = mixup_mse(pred, target, weight)
    loss.backward()
    assert loss == 0 and (pred.grad == 0).all() and (target == 0).all()


def test_same_lambda_includes_warmup_and_mixing_precedes_causal_features():
    torch.manual_seed(43)
    model = SeqModel(ModelConfig(hidden=8, d_in=8, layers=2)).eval()
    x = torch.randn(2, 180, 112)
    y = torch.randn(2, 180, 2)
    xm = mix_sequences(x, y, None, None, [1, 0], [.3, .3])[0]
    torch.testing.assert_close(xm[0], .3 * x[0] + .7 * x[1], rtol=0, atol=0)
    with torch.no_grad():
        f, _ = model.features(xm, model.init_feat_state(xm[:, 0]))
        torch.testing.assert_close(f[:, :, :112], xm)
        torch.testing.assert_close(f[:, 1:, 112:], xm[:, 1:] - xm[:, :-1], rtol=0, atol=0)
        pred = model(xm)[0]
        future = x.clone()
        future[:, 120:] *= -100
        changed = mix_sequences(future, y, None, None, [1, 0], [.3, .3])[0]
        torch.testing.assert_close(model(changed)[0][:, :120], pred[:, :120], rtol=0, atol=0)
        state, parts = None, []
        for xc in xm.split(60, dim=1):
            p, state = model(xc, state)
            parts.append(p)
        torch.testing.assert_close(torch.cat(parts, 1), pred, rtol=1e-5, atol=1e-6)


@cuda
def test_training_uses_sorted_class_indices_and_never_mixes_added_valid(tmp_path, monkeypatch):
    root = harness.synthetic_root(tmp_path, n_train=8, n_valid=4)
    original = np.load(root / "train" / "Y.npy")
    q = LATTICE_Q[np.arange(8) % 4]
    y = (np.sign(original) * q[:, None, None]).astype(np.float32)
    np.save(root / "train" / "Y.npy", y)
    for name in ("train", "valid"):
        np.save(root / name / "ENS6.npy", .4 * np.load(root / name / "Y.npy"))
    seen = []
    real_plan, real_mix = SequenceMixup.plan, mix_sequences

    def always_plan(self, classes):
        for _ in range(100):
            plan = real_plan(self, classes)
            if plan is not None:
                seen.append(classes.copy())
                return plan
        pytest.fail("mixup gate never opened")

    def check_inputs(x, labels, target, row_w, partner, lam):
        actual = np.abs(labels[:, 0, 0].cpu().numpy())
        inferred = np.argmin(np.abs(actual[:, None] - LATTICE_Q), axis=1)
        np.testing.assert_array_equal(inferred, seen[-1])
        torch.testing.assert_close(target, .7 * labels.clamp(-2, 2), rtol=1e-6, atol=1e-7)
        return real_mix(x, labels, target, row_w, partner, lam)

    monkeypatch.setattr(SequenceMixup, "plan", always_plan)
    monkeypatch.setattr(train, "mix_sequences", check_inputs)
    logs, ck = harness.run(monkeypatch, root, tmp_path / "runs", "mix", "--seq-mixup",
                            "--train-on-valid", "all", "--distill", "ENS6", "--distill-alpha", ".5")
    assert len(seen) == 6  # 3 original-train batches/epoch; 2 added-valid batches never call plan
    assert all(r["mixup_batches"] == 3 and np.isfinite(r["train_loss"]) for r in logs)
    fresh = SeqModel(ModelConfig.from_json(ck["config"]))
    fresh.load_state_dict(ck["state_dict"], strict=True)
    assert "mixup" not in ck["config"] and not any("mixup" in k for k in ck["state_dict"])
    meta = json.loads((tmp_path / "runs" / "mix" / "meta.json").read_text())
    assert sum(meta["seq_mixup"]["class_counts"]) == 6
    assert meta["seq_mixup"]["added_valid"] == "unmixed"


@cuda
def test_disabled_mixup_leaves_training_and_rng_bytes_unchanged(tmp_path, monkeypatch):
    root = harness.synthetic_root(tmp_path)
    runs = tmp_path / "runs"
    plain_log, plain = harness.run(monkeypatch, root, runs, "plain")
    def forbidden(*args, **kwargs):
        pytest.fail("disabled mixup performed work")
    for name in ("SequenceMixup", "lattice_classes", "mix_sequences", "mixup_mse"):
        monkeypatch.setattr(train, name, forbidden)
    off_log, off = harness.run(monkeypatch, root, runs, "off")
    assert [r["train_loss"] for r in plain_log] == [r["train_loss"] for r in off_log]
    for k, value in plain["state_dict"].items():
        assert value.numpy().tobytes() == off["state_dict"][k].numpy().tobytes()
    assert "mixup_batches" not in off_log[0]


@pytest.mark.parametrize("options", [["--event-aux"], ["--loss", "corr"], ["--micro-batch", "2"],
                                      ["--distill-weight", "teacher"], ["--dens-drop", ".3"],
                                      ["--no-train-data"], ["--aug-noise", ".2"], ["--aux", "8"]])
def test_unsupported_mixup_modes_fail_before_work(options, monkeypatch, tmp_path):
    out = tmp_path / "not-created"
    monkeypatch.setattr(sys, "argv", ["train", "--name", str(out), "--seq-mixup", *options])
    with pytest.raises(SystemExit) as e:
        train.main()
    assert e.value.code == 2 and not out.exists()
