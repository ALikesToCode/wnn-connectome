import json
import sys

import numpy as np
import pytest
import torch
from connectome.metric import weighted_pearson
from connectome.model import ModelConfig, SeqModel
from scripts.layer_probe import (
    Capture,
    design,
    fold_ids,
    ridge,
    select_ridge,
    six_moments,
    wp,
)


def test_capture_is_passive_and_chunk_causal_and_removes_hooks():
    torch.manual_seed(8)
    model = SeqModel(ModelConfig(hidden=5, d_in=5, layers=2)).double().eval()
    x = torch.randn(3, 20, 112, dtype=torch.float64)
    baseline = model(x)[0]
    with Capture(model) as cap:
        actual = model(x)[0]
        full = {k: v.clone() for k, v in cap.values.items()}
        assert set(full) == {"u", "h1", "h2"}
        assert torch.equal(actual, baseline)
        torch.testing.assert_close(model.head(full["h2"]), baseline)
        state, chunks = None, []
        for a, b in [(0, 7), (7, 13), (13, 20)]:
            _, state = model(x[:, a:b], state)
            chunks.append({k: v.clone() for k, v in cap.values.items()})
        for k, value in full.items():
            torch.testing.assert_close(torch.cat([c[k] for c in chunks], 1), value, atol=1e-12, rtol=1e-12)
    assert not model.rnns[0]._forward_hooks and not model.rnns[0]._forward_pre_hooks
    assert not model.rnns[1]._forward_hooks


def test_design_has_matched_width_controls_and_intercept():
    f = torch.arange(24).reshape(2, 12).double()
    assert design(f, "h2").shape == (2, 5)
    assert design(f, "h1_h2").shape == design(f, "u_h2").shape == design(f, "h2_squared").shape == (2, 9)
    torch.testing.assert_close(design(f, "h1_h2")[:, 1:], f[:, 4:])
    torch.testing.assert_close(design(f, "h2_squared")[:, 5:], f[:, 8:].square())
    with pytest.raises(ValueError):
        design(f, "unknown")


def test_ridge_matches_weighted_standardized_direct_solution():
    torch.manual_seed(3)
    x = torch.cat([torch.ones(100, 1), torch.randn(100, 5) * torch.arange(1, 6)], 1).double()
    y = torch.randn(100, dtype=torch.float64)
    w = torch.rand(100, dtype=torch.float64)
    A, b = x.T @ (w[:, None] * x), x.T @ (w * y)
    beta = ridge(A, b, .01)
    mu = (w[:, None] * x[:, 1:]).sum(0) / w.sum()
    sd = ((w[:, None] * (x[:, 1:] - mu).square()).sum(0) / w.sum()).sqrt()
    z = torch.cat([torch.ones(100, 1), (x[:, 1:] - mu) / sd], 1)
    penalty = torch.eye(6, dtype=torch.float64) * w.sum() * .01
    penalty[0, 0] = 0
    direct = torch.linalg.solve(z.T @ (z * w[:, None]) + penalty, z.T @ (w * y))
    torch.testing.assert_close(x @ beta, z @ direct, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(ridge(A * 7, b * 7, .01), beta)


def test_group_folds_keep_linked_sequences_together_and_are_deterministic():
    groups = np.array([0, 1, 2, 1, 2, 5, 6, 0, 7, 8, 9])
    folds = fold_ids(groups, 4, 7)
    np.testing.assert_array_equal(folds, fold_ids(groups, 4, 7))
    for g in np.unique(groups):
        assert len(np.unique(folds[groups == g])) == 1
    assert set(folds) == {0, 1, 2, 3}


def test_selection_can_reject_every_correction_and_zero_mass_target():
    # Correction directions reverse sign between training and the held-out fold.
    A = torch.ones(4, 1, 1, dtype=torch.float64)
    b = torch.tensor([[1.], [-1.], [1.], [-1.]], dtype=torch.float64)
    c = torch.ones(4, dtype=torch.float64)
    beta, chosen = select_ridge(A, b, c)
    assert chosen["shrink"] == 0 and beta.eq(0).all()
    beta, chosen = select_ridge(A * 0, b * 0, c * 0)
    assert beta.eq(0).all() and chosen["cv_sse_gain"] == 0


def test_clipped_sequence_moments_equal_global_metric_not_mean_sequence_scores():
    rng = np.random.default_rng(11)
    y, p = [rng.normal(size=(4, 30, 2)).astype(np.float64) * 2 for _ in range(2)]
    mask = rng.random((4, 30)) < .4
    moments = six_moments(torch.tensor(y), torch.tensor(p), torch.tensor(mask)).numpy()
    expected = np.mean([weighted_pearson(y[..., k][mask], p[..., k][mask]) for k in range(2)])
    assert wp(moments) == pytest.approx(expected, abs=2e-7)


@pytest.mark.parametrize("proxy", [False, True])
def test_fit_sampling_preserves_population_mass_and_evaluation_matches_full_forward(proxy):
    from scripts.layer_probe import evaluate, extract_fit, fit_heads

    rng = np.random.default_rng(8)
    arrays = {"X": rng.normal(size=(8, 120, 112)).astype(np.float32),
              "Y": rng.normal(size=(8, 120, 2)).astype(np.float32),
              "M": rng.random((8, 120)) < .7, "P3": np.full((8, 120), .3, np.float32)}
    model = SeqModel(ModelConfig(hidden=4, d_in=4)).eval()
    data = extract_fit(model, arrays, np.arange(8), np.arange(8), 7, 3, "cpu", proxy)
    assert len(data[0]) == 56 and data[0].shape[1] == 12
    expected = 8 * 21 * .3 if proxy else arrays["M"][:, 99:].sum()
    assert data[3].sum() == pytest.approx(expected, rel=1e-6)
    heads, choices = fit_heads(data, "cpu")
    assert set(heads) == set(choices) == {"h2", "h1_h2", "u_h2", "h2_squared"}
    result = evaluate(model, arrays, np.arange(8), heads, 3, "cpu", proxy)
    assert all(v.shape == (8, 6, 2) for v in result.values())
    with torch.no_grad():
        p = model(torch.tensor(arrays["X"]))[0]
    row = torch.tensor(arrays["P3"] if proxy else arrays["M"]).clone()
    row[:, :99] = 0
    expected = six_moments(torch.tensor(arrays["Y"]), p, row).numpy()
    np.testing.assert_allclose(result["base"], expected, atol=2e-6, rtol=2e-6)


def test_cli_writes_provenance_and_refuses_to_overwrite_results(tmp_path, monkeypatch):
    from tests.train_harness import write_split

    from scripts import layer_probe as mod

    root, runs = tmp_path / "data", tmp_path / "runs"
    write_split(root, "train", 12, 7)
    write_split(root, "valid", 8, 8)
    run = runs / "base"
    run.mkdir(parents=True)
    (runs / "probes").mkdir()
    np.save(runs / "probes/chain_ids_m2.npy", np.arange(20))
    cfg = ModelConfig(hidden=4, d_in=4)
    model = SeqModel(cfg)
    torch.save({"config": cfg.to_json(), "state_dict": model.state_dict()}, run / "last.pt")
    (run / "meta.json").write_text(json.dumps({"args": {"holdout": 2, "train_on_valid": "", "init": ""}}))
    monkeypatch.setattr(mod, "ROOT", root)
    monkeypatch.setattr(mod, "RUNS", runs)
    monkeypatch.setattr(mod, "VALID_B", np.arange(4, 8))
    monkeypatch.setattr(mod, "bootstrap", lambda *a: [-1, 1])
    out = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["layer_probe", "--run", "base", "--fit-sequences", "8",
                                      "--rows", "8", "--device", "cpu", "--out", str(out)])
    mod.main()
    report = json.loads(out.read_text())
    assert report["fit"] == "train" and len(report["checkpoint_sha256"]) == 64
    assert report["sampled_fit_rows"] == 64
    assert set(report["results"]) == {"B", "B_unlinked", "holdout", "holdout_unlinked"}
    saved = out.read_bytes()
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert e.value.code == 2 and out.read_bytes() == saved
