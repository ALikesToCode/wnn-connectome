import copy
import json
import sys

import numpy as np
import pytest
import torch
from connectome.model import ModelConfig, SeqModel
from connectome.train import weighted_mse
from scripts.gradient_audit import activity, audit, gradient_vectors, vector_summary


def fixture(device="cpu", dtype=torch.float64):
    torch.manual_seed(29)
    model = SeqModel(ModelConfig(hidden=4, d_in=5, layers=2)).to(device=device, dtype=dtype)
    x = torch.randn(4, 18, 112, device=device, dtype=dtype)
    x[:, 3:8] = x[:, 2:3]
    y = torch.randn(4, 18, 2, device=device, dtype=dtype) * 1.2
    teacher = torch.randn_like(y).clamp(-2, 2)
    p3 = torch.rand(4, 18, device=device, dtype=dtype)
    mask = p3 > 0.5
    classes = torch.arange(4, device=device)
    return model, x, y, teacher, p3, mask, classes


def test_class_partition_gradients_reconstruct_production_without_local_normalization():
    model, x, y, teacher, p3, _, classes = fixture()
    pred = model(x)[0]
    row = (p3 + 0.05)[..., None]
    denom = (y.clamp(-2, 2).abs() * row).sum((0, 1))
    losses = {"all": weighted_mse(pred, y, row, teacher)}
    for k in range(4):
        losses[str(k)] = weighted_mse(pred, y, row * (classes == k)[:, None, None], teacher,
                                     normalizer=denom)
    vectors, blocks = gradient_vectors(model, losses)
    torch.testing.assert_close(sum(vectors[str(k)] for k in range(4)), vectors["all"],
                               atol=1e-12, rtol=1e-10)
    assert set(blocks) == {"inp", "rnns.0", "rnns.1", "head"}
    assert sum(b - a for a, b in blocks.values()) == vectors["all"].numel()
    assert all(p.grad is None for p in model.parameters())


def test_activity_uses_whole_price_group_and_real_previous_row():
    x = torch.zeros(1, 4, 112)
    prev = torch.zeros(1, 112)
    prev[:, 4] = 1
    x[:, 1:, 44] = 1
    x[:, 2:, 7] = 1
    x[:, 3:, 52] = 1  # i1 can change while this diagnostic calls the row i0-quiet
    assert activity(x, prev).tolist() == [[2, 1, 2, 0]]


def test_audit_preserves_model_parameters_buffers_gradients_and_state():
    model, x, y, teacher, p3, mask, classes = fixture()
    with torch.no_grad():
        _, state = model(x[:, :3])
    state_before = copy.deepcopy(state)
    before = copy.deepcopy(model.state_dict())
    report, after = audit(model, x[:, 3:], y[:, 3:], teacher[:, 3:], p3[:, 3:], classes,
                          state=state, mask=mask[:, 3:], alpha=0.5)
    assert report["class_reconstruction_relative_error"] < 1e-10
    assert report["tail_reconstruction_relative_error"] < 1e-10
    assert report["production_loss"] > 0
    assert "label_mask" in report["gradients"]
    assert "production__vs__label_mask" in report["alignments"]
    json.dumps(report, allow_nan=False)
    for name, value in before.items():
        torch.testing.assert_close(model.state_dict()[name], value, atol=0, rtol=0)
    for a, b in zip(state[0], state_before[0]):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    for a, b in zip(state[1], state_before[1]):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert all(p.grad is None for p in model.parameters())
    assert all(not h.requires_grad for h in after[1])


def test_zero_weight_and_empty_class_report_is_finite_and_undefined_angles_are_null():
    model, x, y, teacher, p3, mask, classes = fixture()
    y.zero_()
    mask.zero_()
    classes.zero_()
    report, _ = audit(model, x, y, teacher, p3, classes, mask=mask, lo=4)
    assert report["production_loss"] == 0
    assert report["class_reconstruction_relative_error"] == 0
    assert report["gradients"]["production"]["all"]["norm"] == 0
    assert report["alignments"]["production__vs__label_mask"]["all"] is None
    json.dumps(report, allow_nan=False)


def test_no_mask_does_not_report_ground_truth_scored_objective():
    model, x, y, teacher, p3, _, classes = fixture()
    report, _ = audit(model, x, y, teacher, p3, classes, lo=5)
    assert "label_mask" not in report["gradients"]
    assert report["scored_rows"] is None
    assert report["rows"] == 4 * 13
    assert sum(report["class_rows"]) == report["rows"]


def test_gradient_alignment_and_clipping_summary_are_not_mass_shares():
    a = torch.tensor([3., 4.], dtype=torch.float64)
    s = vector_summary(a, {"block": (0, 2)}, clip=1)
    assert s["all"]["norm"] == 5
    assert s["all"]["clip_factor"] == pytest.approx(1 / (5 + 1e-6))
    assert s["block"]["norm"] == 5


@pytest.mark.parametrize("alpha,floor,lo", [(-0.1, .05, 0), (1.1, .05, 0), (1., -.1, 0),
                                            (1., .05, -1), (1., .05, 18)])
def test_invalid_audit_parameters_fail(alpha, floor, lo):
    model, x, y, teacher, p3, mask, classes = fixture()
    with pytest.raises(ValueError):
        audit(model, x, y, teacher, p3, classes, mask=mask, alpha=alpha, floor=floor, lo=lo)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_retained_gru_graph_reconstructs_class_gradients():
    model, x, y, teacher, p3, mask, classes = fixture("cuda", torch.float32)
    report, _ = audit(model, x, y, teacher, p3, classes, mask=mask, lo=3)
    assert report["class_reconstruction_relative_error"] < 2e-5
    assert report["tail_reconstruction_relative_error"] < 2e-5
    json.dumps(report, allow_nan=False)


def test_cli_replays_fixed_checkpoint_and_preserves_existing_report(tmp_path, monkeypatch):
    from tests.train_harness import write_split

    from scripts import gradient_audit as mod

    root, runs = tmp_path / "data", tmp_path / "runs"
    write_split(root, "valid", 8, 8)
    np.save(root / "valid/ENS6.npy", np.load(root / "valid/Y.npy") * .5)
    run = runs / "base"
    run.mkdir(parents=True)
    (runs / "probes").mkdir()
    np.save(runs / "probes/valid_tick.npy", np.tile(mod.LATTICE_Q, 2))
    model = SeqModel(ModelConfig(hidden=4, d_in=4))
    torch.save({"config": model.cfg.to_json(), "state_dict": model.state_dict()}, run / "last.pt")
    recipe = {"loss": "mse", "distill_weight": "label", "row_weight": 1, "distill": "ENS6",
              "p_name": "P3", "chunk": 100, "distill_alpha": 1., "row_floor": .05}
    (run / "meta.json").write_text(json.dumps({"args": recipe}))
    monkeypatch.setattr(mod, "ROOT", root)
    monkeypatch.setattr(mod, "RUNS", runs)
    monkeypatch.setattr(mod, "VALID_B", np.arange(4, 8))
    out = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["gradient_audit", "--run", "base", "--sequences", "4",
                                      "--batch", "4", "--windows", "0", "100", "--device", "cpu",
                                      "--out", str(out)])
    mod.main()
    report = json.loads(out.read_text())
    assert report["cohort"] == "valid-B" and len(report["checkpoint_sha256"]) == 64
    assert len(report["batches"]) == 2
    assert report["batches"][0]["rows"] == 4
    assert report["batches"][1]["rows"] == 400
    saved = out.read_bytes()
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert e.value.code == 2 and out.read_bytes() == saved
