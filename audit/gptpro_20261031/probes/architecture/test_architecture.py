"""Meaningful contract tests for the experimental architecture, including real loaders."""
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from connectome import data
from connectome.hybrid import delta_rule_chunked
from connectome.model import ModelConfig, SeqModel
from connectome.train import weighted_mse
from architecture.delta import chunked, recurrent
from architecture.evaluation import evaluate_checkpoint, replay
from architecture.export import export_model
from architecture.model import BranchConfig, DeltaGRU, beta_gate, checkpoint_payload, model_from_checkpoint
from architecture.provenance import verify_history
from architecture.runtime import PredictionModel
from architecture.train_pilot import parse_args, run
from architecture.compare import paired_delta, chain_interval
from architecture.preflight import check as preflight_check
from audit_probes.evidence_core import moments, score_moments

torch.set_num_threads(1)


def base_model(hidden=8):
    torch.manual_seed(91)
    return SeqModel(ModelConfig(hidden=hidden, d_in=hidden))


def opened_model(mode="signed", hidden=8):
    m = DeltaGRU(base_model(hidden), BranchConfig(mode=mode))
    with torch.no_grad():
        m.branch.head.weight.normal_(0, .03)
        m.branch.gates.weight.normal_(0, .005)
        m.branch.gates.bias[4:] = 3.  # exercises erase>1, not just the initial .5 regime
    return m.eval()


def test_initial_gate_value_derivative_and_positive_beta():
    for mode in ("signed", "unsigned"):
        z = torch.zeros(1, requires_grad=True)
        beta = beta_gate(z, mode)
        assert float(beta.detach()) == pytest.approx(.5, abs=1e-7)
        assert float(torch.autograd.grad(beta.sum(), z)[0]) == pytest.approx(.25, abs=1e-7)
    z = torch.tensor([-20., 0., 20.])
    assert (beta_gate(z, "signed") > 0).all()
    assert beta_gate(z, "signed")[-1] > 1


def test_separate_erase_write_wy_matches_recurrence_and_gradients():
    torch.manual_seed(4)
    shape = (2, 2, 83, 5)
    inputs = [F.normalize(torch.randn(shape, dtype=torch.float64), dim=-1).requires_grad_() for _ in range(2)]
    inputs += [torch.randn(shape, dtype=torch.float64).tanh().requires_grad_()]
    inputs += [(torch.rand(shape[:3], dtype=torch.float64)*-.15-.001).requires_grad_(),
               (torch.rand(shape[:3], dtype=torch.float64)*1.95+.01).requires_grad_(),
               torch.rand(shape[:3], dtype=torch.float64).requires_grad_(),
               torch.randn(2, 2, 5, 5, dtype=torch.float64).requires_grad_()]
    o1, s1 = recurrent(*inputs)
    o2, s2 = chunked(*inputs, chunk=16)
    torch.testing.assert_close(o1, o2, atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(s1, s2, atol=2e-12, rtol=2e-12)
    g1 = torch.autograd.grad(o1.square().sum()+s1.square().sum(), inputs, retain_graph=True)
    g2 = torch.autograd.grad(o2.square().sum()+s2.square().sum(), inputs)
    for a, b in zip(g1, g2):
        torch.testing.assert_close(a, b, atol=2e-10, rtol=2e-10)


def test_equal_erase_write_reduces_to_existing_repo_delta():
    torch.manual_seed(9)
    q, k, v = [F.normalize(torch.randn(1, 2, 129, 8), dim=-1) for _ in range(3)]
    alpha = torch.full((1, 2, 129), -.02)
    beta = torch.rand(1, 2, 129)*1.8
    state = torch.randn(1, 2, 8, 8)
    old = delta_rule_chunked(q, k, v, alpha, beta, state)
    new = chunked(q, k, v, alpha, beta, beta, state)
    for a, b in zip(old, new):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)


def test_homogeneous_transition_forgetting_precedes_erasure():
    k = torch.tensor([[[[1., 0.]]]])
    state = torch.tensor([[[[1., 0.], [0., 1.]]]])
    alpha, erase = .3, 1.9
    _, actual = recurrent(k, k, torch.zeros_like(k), torch.full((1, 1, 1), math.log(alpha)),
                         torch.full((1, 1, 1), erase), torch.ones(1, 1, 1)*.5, state)
    expected = alpha*(torch.eye(2)-erase*torch.tensor([[1., 0.], [0., 0.]]))
    torch.testing.assert_close(actual[0, 0], expected)
    assert actual[0, 0, 0, 0] < 0
    assert torch.linalg.matrix_norm(actual, ord=2) <= alpha+1e-7
    # Incorrect alpha*S-beta*k*k^T*S would have -1.6 here, and fails this check.
    assert float(actual[0, 0, 0, 0]) == pytest.approx(-.27, abs=1e-7)


def test_zero_head_identity_and_gradient_opens_after_head_update():
    m = DeltaGRU(base_model(), BranchConfig())
    x = torch.randn(2, 130, 112)
    y = torch.randn(2, 130, 2)
    expected, _ = m.base(x)
    pred, _ = m(x)
    assert torch.equal(pred, expected)
    opt = torch.optim.AdamW(m.parameters(), lr=.001)
    weighted_mse(pred, y).backward()
    assert m.branch.head.weight.grad.abs().sum() > 0
    assert m.branch.qkv.weight.grad.abs().sum() == 0
    opt.step()
    opt.zero_grad()
    pred, _ = m(x)
    weighted_mse(pred, y).backward()
    assert torch.isfinite(m.branch.qkv.weight.grad).all()
    assert m.branch.qkv.weight.grad.abs().sum() > 0


def test_matched_parameter_count_and_initial_function():
    u = DeltaGRU(base_model(), BranchConfig(mode="unsigned"))
    s = DeltaGRU(base_model(), BranchConfig(mode="signed"))
    s.load_state_dict(u.state_dict())
    assert sum(p.numel() for p in u.parameters()) == sum(p.numel() for p in s.parameters())
    with torch.no_grad():
        u.branch.head.weight.fill_(.01)
        s.branch.head.weight.fill_(.01)
        x = torch.randn(2, 130, 112)
        torch.testing.assert_close(u(x)[0], s(x)[0], atol=1e-7, rtol=1e-7)


@torch.no_grad()
def test_prefix_causality_chunk_boundaries_and_sequence_reset():
    m = opened_model()
    x = torch.randn(2, 211, 112)
    full, _ = m(x)
    altered = x.clone()
    altered[:, 137:] = torch.randn_like(altered[:, 137:])*50
    torch.testing.assert_close(full[:, :137], m(altered)[0][:, :137], atol=3e-6, rtol=3e-6)
    state, parts = None, []
    for a, b in ((0, 1), (1, 99), (99, 127), (127, 211)):
        out, state = m(x[:, a:b], state)
        parts.append(out)
    torch.testing.assert_close(full, torch.cat(parts, 1), atol=5e-6, rtol=5e-6)
    torch.testing.assert_close(full[1:2], m(x[1:2])[0], atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(full[:, :1], m(x[:, :1])[0], atol=2e-6, rtol=2e-6)


@torch.no_grad()
def test_full_20k_finite_signed_carry_stress():
    # Same key, alpha≈1, erase almost2: deliberately alternating homogeneous carry.
    L = 20000
    k = torch.zeros(1, 1, L, 4)
    k[..., 0] = 1
    q, v = k, torch.ones_like(k)
    a = torch.full((1, 1, L), -1e-5)
    e, w = torch.full_like(a, 1.999), torch.full_like(a, .999)
    out, state = chunked(q, k, v, a, e, w, torch.ones(1, 1, 4, 4), chunk=64)
    assert torch.isfinite(out).all() and torch.isfinite(state).all()
    assert out.abs().max() < 2
    ref, rs = recurrent(q[:, :, :129], k[:, :, :129], v[:, :, :129], a[:, :, :129], e[:, :, :129], w[:, :, :129], torch.ones(1, 1, 4, 4))
    torch.testing.assert_close(out[:, :, :129], ref, atol=2e-5, rtol=2e-5)


def test_checkpoint_rebuild_and_fail_closed_ordinary_loader():
    m = opened_model()
    ckpt = checkpoint_payload(m, {"test": True})
    rebuilt = model_from_checkpoint(ckpt)
    x = torch.randn(1, 100, 112)
    torch.testing.assert_close(m(x)[0], rebuilt(x)[0], atol=0, rtol=0)
    with pytest.raises(RuntimeError):
        base_model().load_state_dict(ckpt["state_dict"], strict=True)
    del ckpt["branch_config"]["erase_max"]
    with pytest.raises(ValueError, match="numerical contract"):
        model_from_checkpoint(ckpt)


@pytest.mark.parametrize("maximum,floor,microchunk", [(1.8, 1e-4, 16), (1.7, 2e-4, 8)])
@torch.no_grad()
def test_full_model_alternating_resonance_and_nondefault_saved_contract(tmp_path, maximum, floor, microchunk):
    m = DeltaGRU(base_model(), BranchConfig(heads=1, width=1, timescales=(1000.,),
                 erase_max=maximum, min_decay=floor, chunk=microchunk)).eval()
    m.branch.qkv.weight.zero_()
    m.branch.qkv.weight[0, 0] = m.branch.qkv.weight[1, 0] = 1
    m.branch.qkv.weight[2, 1] = 100
    m.branch.gates.weight.zero_()
    m.branch.gates.bias[:] = torch.tensor([-30., 30.])
    m.branch.head.weight[:, 0] = torch.tensor([.25, -.25])
    x = np.zeros((20000, 112), np.float32)
    x[:, 0] = 1
    x[:, 1] = np.arange(len(x))%2*2-1
    expected, state = [], None
    for s in range(0, len(x), 1000):
        p, state = m(torch.from_numpy(x[None, s:s+1000]), state)
        expected.append(p.numpy()[0])
    expected = np.concatenate(expected)
    rebuilt = model_from_checkpoint(checkpoint_payload(m, {}))
    assert rebuilt.branch.cfg.erase_max == maximum and rebuilt.branch.cfg.min_decay == floor
    assert rebuilt.branch.cfg.chunk == microchunk
    export = export_model(rebuilt, tmp_path/"cpu")
    cfg = json.loads((export/"architecture.json").read_text())
    assert cfg["erase_max"] == maximum and cfg["min_decay"] == floor and cfg["training_wy_chunk"] == microchunk
    cpu = PredictionModel(export)
    actual = np.stack([cpu.predict(SimpleNamespace(seq_ix=3, step_in_seq=i, need_prediction=True, state=row))
                       for i, row in enumerate(x)])
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    assert np.max(np.abs(actual-expected)) < 2e-5


@torch.no_grad()
def test_cpu_export_20k_warmup_prefix_reset_and_nonzero_head(tmp_path):
    m = opened_model(hidden=128)
    x = np.random.default_rng(54).normal(0, .2, (20000, 112)).astype(np.float32)
    out = export_model(m, tmp_path/"export")
    cpu = PredictionModel(out)
    expected, state = [], None
    for s in range(0, len(x), 1000):
        p, state = m(torch.from_numpy(x[None, s:s+1000]), state)
        expected.append(p.numpy()[0])
    expected = np.concatenate(expected)
    got = []
    for i, row in enumerate(x):
        p = cpu.predict(SimpleNamespace(seq_ix=7, step_in_seq=i, need_prediction=i>=99, state=row))
        if i < 99:
            assert p is None
        else:
            got.append(p)
    error = float(np.max(np.abs(np.stack(got)-expected[99:])))
    assert error < 2e-5, error
    # New sequence after 20,000 rows must have zero delta and zero matrix memory.
    fresh = PredictionModel(out)
    row = x[99]
    a = cpu.predict(SimpleNamespace(seq_ix=8, step_in_seq=0, need_prediction=True, state=row))
    b = fresh.predict(SimpleNamespace(seq_ix=0, step_in_seq=0, need_prediction=True, state=row))
    np.testing.assert_array_equal(a, b)
    assert sum(p.stat().st_size for p in out.rglob("*") if p.is_file() and "__pycache__" not in str(p)) < 2_000_000
    # Shipping entry point works without the repo/package on sys.path and does not import Torch.
    code = "import sys; from solution import PredictionModel; m=PredictionModel(); assert 'torch' not in sys.modules; print('TORCH_FREE_OK')"
    result = subprocess.run([sys.executable, "-c", code], cwd=out, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "TORCH_FREE_OK" in result.stdout


def write_sources(root):
    rng = np.random.default_rng(55)
    for split, n in (("train", 6), ("valid", 4)):
        folder = root/split
        folder.mkdir(parents=True)
        x = rng.normal(size=(n, 131, 112)).astype(np.float32)*.1
        y = np.stack([x[..., 0]*5+x[..., 1], -x[..., 0]*4+x[..., 2]], -1).astype(np.float32)
        values = {"X": x, "Y": y, "M": rng.random((n, 131)) > .5,
                  "P3": rng.random((n, 131)).astype(np.float16), "ENS6": (y*.8).astype(np.float16),
                  "seq_ix": np.arange(n, dtype=np.int64)+100}
        for name, value in values.items():
            np.save(folder/(name+".npy"), value)
    chains = root/"chains.npy"
    np.save(chains, np.arange(10, dtype=np.int64))
    return chains


def write_initializer(folder):
    folder.mkdir()
    ckpt = folder/"last.pt"
    model = base_model()
    torch.save({"config": model.cfg.to_json(), "state_dict": model.state_dict()}, ckpt)
    (folder/"meta.json").write_text(json.dumps({"args": {"train_on_valid": "", "no_train_data": False, "init": ""}}))
    return ckpt


def test_real_split_loader_loss_training_checkpoint_replay_and_paired_order(tmp_path, monkeypatch):
    root = tmp_path/"data"
    chain = write_sources(root)
    monkeypatch.setattr(data, "ROOT", root)
    init = write_initializer(tmp_path/"initial")
    metas = []
    for arm in ("base", "unsigned", "signed"):
        args = parse_args(["--init", str(init), "--out", str(tmp_path/arm), "--arm", arm,
                           "--objective", "mixed", "--data-root", str(root), "--device", "cpu",
                           "--epochs", "1", "--batch", "2", "--chunk", "64", "--holdout", "2",
                           "--chains", str(chain), "--eval-batch", "2", "--threads", "1"])
        meta = run(args)
        assert meta["complete"] is True and meta["optimizer_steps"] == 4
        assert (tmp_path/arm/"evaluation"/"report.json").exists()
        ckpt = torch.load(tmp_path/arm/"last.pt", weights_only=True)
        assert ckpt["branch_config"] is None if arm == "base" else ckpt["branch_config"]["mode"] == arm
        metas.append(meta)
    assert len({m["order_sha256"] for m in metas}) == 1
    assert len({json.dumps(m["cohort"]) for m in metas}) == 1
    assert len({m["initializer"]["sha256"] for m in metas}) == 1


@pytest.mark.parametrize("valid", ["A", "B", "all"])
def test_validation_fit_initializer_is_rejected(tmp_path, valid):
    ckpt = write_initializer(tmp_path/"initial")
    ckpt.with_name("meta.json").write_text(json.dumps({"args": {"train_on_valid": valid, "no_train_data": True, "init": ""}}))
    with pytest.raises(ValueError, match="initializer"):
        verify_history(ckpt, torch.load(ckpt, weights_only=True))


def test_unknown_initializer_history_and_nonfinite_export_rejected(tmp_path):
    ckpt = write_initializer(tmp_path/"initial")
    ckpt.with_name("meta.json").unlink()
    with pytest.raises(ValueError, match="missing initializer metadata"):
        verify_history(ckpt, torch.load(ckpt, weights_only=True))
    m = opened_model()
    with torch.no_grad():
        m.branch.head.weight[0, 0] = torch.nan
    with pytest.raises(ValueError, match="nonfinite"):
        export_model(m, tmp_path/"bad_export")
    assert not (tmp_path/"bad_export").exists()


def test_profile_is_incomplete_even_if_update_limit_covers_configured_schedule(tmp_path, monkeypatch):
    root = tmp_path/"data"
    chain = write_sources(root)
    monkeypatch.setattr(data, "ROOT", root)
    init = write_initializer(tmp_path/"initial")
    a = parse_args(["--init", str(init), "--out", str(tmp_path/"profile"), "--arm", "signed",
                    "--objective", "mixed", "--data-root", str(root), "--device", "cpu",
                    "--epochs", "1", "--batch", "2", "--chunk", "64", "--holdout", "2",
                    "--max-updates", "999", "--threads", "1", "--chains", str(chain)])
    meta = run(a)
    assert meta["complete"] is False and meta["candidate_eligible"] is False
    assert not (a.out/"evaluation").exists()
    ckpt = torch.load(a.out/"last.pt", weights_only=True)
    with pytest.raises(ValueError, match="completed"):
        verify_history(a.out/"last.pt", ckpt)


def test_missing_p3_replay_guard_fails_closed(tmp_path, monkeypatch):
    root = tmp_path/"data"
    write_sources(root)
    monkeypatch.setattr(data, "ROOT", root)
    init = write_initializer(tmp_path/"initial")
    (root/"train"/"P3.npy").unlink()
    with pytest.raises(ValueError, match="aligned P3"):
        evaluate_checkpoint(init, tmp_path/"eval", data_root=root, device="cpu", holdout=2)


def test_recipe_mean_is_not_an_ensemble_score_and_bootstrap_is_paired():
    rng = np.random.default_rng(117)
    y = rng.normal(size=(7, 43, 2))
    baseline = rng.normal(size=(3, 7, 43, 2))
    candidate = baseline.copy()
    candidate[0] = y+.2*rng.normal(size=y.shape)
    candidate[1] = -y+.2*rng.normal(size=y.shape)
    candidate[2] = .5*y+rng.normal(size=y.shape)
    def gather(pred):
        return np.asarray([[moments(yy, pp, np.ones(len(yy))) for yy, pp in zip(y, seed)] for seed in pred])
    b, c = gather(baseline), gather(candidate)
    actual = paired_delta(c, b)
    manual = np.stack([score_moments(c[i].sum(0))-score_moments(b[i].sum(0)) for i in range(3)])
    np.testing.assert_allclose(actual, manual, atol=0, rtol=0)
    ensemble_delta = (score_moments(gather(candidate.mean(0, keepdims=True))[0].sum(0))
                      -score_moments(gather(baseline.mean(0, keepdims=True))[0].sum(0))).mean()
    assert abs(actual.mean()-ensemble_delta) > .01
    # Paired shared draws produce exactly zero for identical models across every seed.
    assert chain_interval(b, b, np.array([0, 0, 1, 2, 3, 3, 4]), draws=500) == [0., 0.]


def test_base_preflight_authenticates_seed_and_original_schedule(tmp_path):
    paths = {}
    for seed in range(3):
        ckpt = write_initializer(tmp_path/f"seed{seed}")
        args = {"seed": seed, "epochs": 6, "batch": 128, "chunk": 1000, "distill": "ENS6", "distill_alpha": 1.,
                "lr": .002, "wd": 1e-4, "warmup_frac": .03, "clip": 1., "loss": "mse", "holdout": 400,
                "row_weight": 1., "row_floor": .05, "p_name": "P3", "amp": "none", "optimizer": "adamw",
                "train_on_valid": "", "no_train_data": False, "init": ""}
        ckpt.with_name("meta.json").write_text(json.dumps({"args": args, "n_train": 10207, "optimizer_steps": 9480}))
        paths[seed] = ckpt
    report = preflight_check(paths)
    assert len(report["bases"]) == 3
    meta = json.loads(paths[2].with_name("meta.json").read_text())
    meta["args"]["lr"] = .003
    paths[2].with_name("meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="recipes differ"):
        preflight_check(paths)
