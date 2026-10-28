import copy
import json
import sys

import numpy as np
import pytest
import torch
from connectome.model import ModelConfig, SeqModel
from scripts.state_intervention import forward, transition_kind


def fixture():
    torch.manual_seed(41)
    model = SeqModel(ModelConfig(hidden=4, d_in=4)).double().eval()
    x = torch.randn(2, 37, 112, dtype=torch.float64)
    x[:, 8:15] = x[:, 7:8]
    x[:, 15:20, :52] = x[:, 14:15, :52]
    x[:, 20:25, :22] = x[:, 19:20, :22]
    uniforms = torch.rand(2, 37, dtype=torch.float64)
    return model, x, uniforms


def test_transition_partition_is_current_input_only_and_uses_boundary_previous_row():
    x = torch.zeros(1, 5, 112)
    x[:, 1:, 104] = 1
    x[:, 2:, 52] = 1
    x[:, 3:, 22] = 1
    x[:, 4:, 0] = 1
    prev = torch.zeros(1, 112)
    assert transition_kind(x, prev).tolist() == [[0, 4, 1, 2, 3]]
    prev[:, 0] = 1
    assert transition_kind(x, prev)[0, 0] == 3


@pytest.mark.parametrize("chunk", [1, 9, 37])
def test_no_intervention_matches_native_model_and_feature_state(chunk):
    model, x, _ = fixture()
    expected, want = model(x)
    state, parts = None, []
    for s in range(0, x.shape[1], chunk):
        p, state, held = forward(model, x[:, s:s + chunk], state)
        parts.append(p)
        assert not held.any()
    torch.testing.assert_close(torch.cat(parts, 1), expected, atol=1e-12, rtol=1e-11)
    for a, b in zip(state[0], want[0]):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("options", [{"kind": 0}, {"kind": 1}, {"kind": 2}, {"kind": 3}, {"rate": .4}])
def test_interventions_are_prefix_causal_chunk_equivalent_and_non_mutating(options):
    model, x, uniforms = fixture()
    weights = copy.deepcopy(model.state_dict())
    full, _, _ = forward(model, x, uniforms=uniforms, **options)
    changed = x.clone()
    changed[:, 25:] += 10
    p, _, _ = forward(model, changed, uniforms=uniforms, **options)
    torch.testing.assert_close(p[:, :25], full[:, :25], atol=1e-12, rtol=1e-11)
    state, parts = None, []
    for s in range(0, x.shape[1], 7):
        p, state, _ = forward(model, x[:, s:s + 7], state, uniforms=uniforms[:, s:s + 7], **options)
        parts.append(p)
    torch.testing.assert_close(torch.cat(parts, 1), full, atol=1e-12, rtol=1e-11)
    for key, value in weights.items():
        torch.testing.assert_close(model.state_dict()[key], value, atol=0, rtol=0)
    assert all(p.grad is None for p in model.parameters())


def test_holding_all_subsequent_states_still_updates_exact_feature_history():
    model, x, uniforms = fixture()
    p, state, held = forward(model, x[:, :7], uniforms=uniforms[:, :7], rate=1.)
    assert not held[:, 0].any() and held[:, 1:].all()
    torch.testing.assert_close(p, p[:, :1].expand_as(p), atol=0, rtol=0)
    torch.testing.assert_close(state[0][0], x[:, 6], atol=0, rtol=0)
    later, after, held = forward(model, x[:, 7:10], state, uniforms=uniforms[:, 7:10], rate=1.)
    torch.testing.assert_close(later, p[:, :1].expand_as(later), atol=0, rtol=0)
    torch.testing.assert_close(after[0][0], x[:, 9], atol=0, rtol=0)
    for a, b in zip(state[1], after[1]):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("options", [{"kind": -1}, {"rate": -0.1}, {"rate": 1.1}, {"kind": 1, "rate": .2}])
def test_invalid_controls_are_rejected(options):
    model, x, uniforms = fixture()
    with pytest.raises(ValueError):
        forward(model, x, uniforms=uniforms, **options)


def test_random_control_requires_explicit_matching_uniforms():
    model, x, _ = fixture()
    with pytest.raises(ValueError, match="uniform"):
        forward(model, x, rate=.1)
    with pytest.raises(ValueError, match="uniform"):
        forward(model, x, uniforms=torch.ones(1, 1), rate=.1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_packed_intervention_preserves_chunk_and_prefix_equivalence(monkeypatch):
    # Match the diagnostic CLI, regardless of earlier training tests enabling TF32.
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    model, x, uniforms = fixture()
    model, x, uniforms = model.float().cuda(), x.float().cuda(), uniforms.float().cuda()
    full, _, _ = forward(model, x, rate=.3, uniforms=uniforms)
    p1, state, _ = forward(model, x[:, :19], rate=.3, uniforms=uniforms[:, :19])
    p2, _, _ = forward(model, x[:, 19:], state, rate=.3, uniforms=uniforms[:, 19:])
    torch.testing.assert_close(torch.cat([p1, p2], 1), full, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(forward(model, x)[0], model(x)[0], atol=2e-6, rtol=2e-5)


def test_cli_selects_on_A_and_preserves_existing_report(tmp_path, monkeypatch):
    from scripts import state_intervention as mod

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", torch.backends.cuda.matmul.allow_tf32)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32)
    rng = np.random.default_rng(6)
    arrays = {}
    for name, n in (("train", 12), ("valid", 8)):
        arrays[name] = {"X": rng.normal(size=(n, 130, 112)).astype(np.float32),
                        "Y": rng.normal(size=(n, 130, 2)).astype(np.float32),
                        "M": rng.random((n, 130)) < .5, "P3": rng.random((n, 130)).astype(np.float32)}
    run = tmp_path / "runs/base"
    run.mkdir(parents=True)
    (tmp_path / "runs/probes").mkdir()
    np.save(tmp_path / "runs/probes/chain_ids_m2.npy", np.arange(20))
    model = SeqModel(ModelConfig(hidden=4, d_in=4))
    torch.save({"config": model.cfg.to_json(), "state_dict": model.state_dict()}, run / "last.pt")
    (run / "meta.json").write_text(json.dumps({"args": {"holdout": 2, "train_on_valid": "", "init": ""}}))
    monkeypatch.setattr(mod, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(mod, "open_split", arrays.__getitem__)
    monkeypatch.setattr(mod, "VALID_B", np.arange(4, 8))
    monkeypatch.setattr(mod, "bootstrap", lambda *a: [-1, 1])
    out = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", ["state_intervention", "--run", "base", "--device", "cpu",
                                      "--sequences", "2", "--fit-sequences", "4", "--out", str(out)])
    mod.main()
    report = json.loads(out.read_text())
    expected = max(("base", *(f"hold_{k}" for k in mod.KINDS)),
                   key=lambda k: report["results"]["A"]["modes"][k]["wp"])
    assert report["A_selected_mode"] == expected
    assert report["fit_rate_sequence_ids"] == [0, 1, 2, 3]
    assert len(report["results"]["B"]["sequence_ids"]) == 2
    assert all(0 <= v <= 1 for v in report["A_rates"].values())
    before = out.read_bytes()
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert e.value.code == 2 and out.read_bytes() == before
