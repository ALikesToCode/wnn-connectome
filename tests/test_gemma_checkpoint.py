import numpy as np
import pytest
import torch

from connectome import gemma_checkpoint


def test_adapter_resume_restores_parameters_optimizer_and_random_streams(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", list)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda states: None)
    model = torch.nn.Linear(2, 1)
    model.feats = torch.nn.Module()
    model.feats.register_buffer("feat_mean", torch.zeros(2))
    model.feats.register_buffer("feat_std", torch.ones(2))
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    rng = np.random.default_rng(3)
    path, args = tmp_path / "resume.pt", {"steps": 3500}
    expected = model.weight.detach().clone()
    gemma_checkpoint.save(path, model, optimizer, rng, 20, args)
    expected_random = rng.random(3)
    expected_torch = torch.rand(3)
    with torch.no_grad():
        model.weight.zero_()
        model.feats.feat_std.fill_(9)
    assert gemma_checkpoint.restore(path, model, optimizer, rng, args) == 20
    assert torch.equal(model.weight, expected)
    assert torch.equal(model.feats.feat_std, torch.ones(2))
    np.testing.assert_array_equal(rng.random(3), expected_random)
    assert torch.equal(torch.rand(3), expected_torch)
    assert all(state["step"] == 1 for state in optimizer.state.values())
    with pytest.raises(ValueError, match="recipe"):
        gemma_checkpoint.restore(path, model, optimizer, rng, {"steps": 4000})


def test_failed_checkpoint_write_preserves_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "resume.pt"
    path.write_bytes(b'previous')
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", list)
    model = torch.nn.Linear(1, 1)
    model.feats = type("Features", (), {"feat_mean": torch.zeros(1), "feat_std": torch.ones(1)})()
    optimizer = torch.optim.AdamW(model.parameters())

    def interrupted_save(state, temporary):
        temporary.write_bytes(b'partial')
        raise OSError("interrupted")

    monkeypatch.setattr(torch, "save", interrupted_save)
    with pytest.raises(OSError, match="interrupted"):
        gemma_checkpoint.save(path, model, optimizer, np.random.default_rng(0), 1, {})
    assert path.read_bytes() == b'previous'
