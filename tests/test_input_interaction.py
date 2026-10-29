"""Input interactions preserve the base initialization and causal checkpoint contract."""
import copy
import sys

import pytest
import torch

from connectome.export import export_submission
from connectome.input_interaction import InputInteraction
from connectome.model import ModelConfig, SeqModel
from connectome.train import main
from tests import train_harness as harness


def model(kind="", rank=0):
    return SeqModel(ModelConfig(hidden=8, d_in=8,
                                extra={"input_interaction": kind, "interaction_rank": rank})).double()


def test_modes_share_base_weights_rng_initial_predictions_and_parameter_budget():
    models, rngs = [], []
    for kind in ("", "bilinear", "additive"):
        torch.manual_seed(902)
        models.append(model(kind, 4 if kind else 0))
        rngs.append(torch.get_rng_state())
    x = torch.randn(2, 23, 112, dtype=torch.float64)
    plain, bilinear, additive = models
    for candidate, rng in zip(models[1:], rngs[1:]):
        assert torch.equal(rng, rngs[0])
        for key, value in plain.state_dict().items():
            torch.testing.assert_close(candidate.state_dict()[key], value, atol=0, rtol=0)
        torch.testing.assert_close(candidate(x)[0], plain(x)[0], atol=0, rtol=0)
    for key, value in bilinear.state_dict().items():
        torch.testing.assert_close(additive.state_dict()[key], value, atol=0, rtol=0)
    assert sum(p.numel() for p in bilinear.parameters()) - sum(p.numel() for p in plain.parameters()) == 4 * (224 * 2 + 8)


def test_bilinear_branch_represents_cross_coordinate_product_and_backpropagates():
    branch = InputInteraction(3, 1, 1, "bilinear").double()
    with torch.no_grad():
        branch.left.weight.copy_(torch.tensor([[1., 0., 0.]]))
        branch.right.weight.copy_(torch.tensor([[0., 1., 0.]]))
        branch.out.weight.fill_(1)
    x = torch.tensor([[[2., 3., 9.], [-4., 5., 11.]]], dtype=torch.float64, requires_grad=True)
    torch.testing.assert_close(branch(x).squeeze(-1), x[..., 0] * x[..., 1], atol=0, rtol=0)
    branch(x).sum().backward()
    torch.testing.assert_close(x.grad[..., 0], x[..., 1], atol=0, rtol=0)
    torch.testing.assert_close(x.grad[..., 1], x[..., 0], atol=0, rtol=0)
    assert all(p.grad.abs().sum() > 0 for p in branch.parameters())


@pytest.mark.parametrize("kind", ["bilinear", "additive"])
def test_learned_branch_is_causal_chunk_invariant_resettable_and_serializable(kind):
    torch.manual_seed(903)
    candidate = model(kind, 4)
    x = torch.randn(2, 47, 112, dtype=torch.float64)
    opt = torch.optim.AdamW(candidate.parameters(), lr=.01)
    for _ in range(2):
        opt.zero_grad()
        (candidate(x)[0] - .7).square().mean().backward()
        opt.step()
    assert all(p.grad.abs().sum() > 0 for p in candidate.input_interaction.parameters())
    with torch.no_grad():
        full, final = candidate(x)
        for chunk in (1, 11):
            state, outputs = None, []
            for s in range(0, x.shape[1], chunk):
                y, state = candidate(x[:, s:s + chunk], state)
                outputs.append(y)
            torch.testing.assert_close(torch.cat(outputs, 1), full, atol=1e-12, rtol=1e-11)
            for got, want in zip(state[1], final[1]):
                torch.testing.assert_close(got, want, atol=1e-12, rtol=1e-11)
        changed = x.clone()
        changed[:, 20:] += 30
        torch.testing.assert_close(candidate(changed)[0][:, :20], full[:, :20], atol=0, rtol=0)
        restored = SeqModel(ModelConfig.from_json(candidate.cfg.to_json())).double()
        restored.load_state_dict(copy.deepcopy(candidate.state_dict()), strict=True)
        torch.testing.assert_close(restored(x)[0], full, atol=0, rtol=0)
        torch.testing.assert_close(candidate(x)[0], full, atol=0, rtol=0)


@pytest.mark.parametrize("extra,d_in", [
    ({"input_interaction": "bilinear"}, 8),
    ({"interaction_rank": 4}, 8),
    ({"input_interaction": "bilinear", "interaction_rank": -1}, 8),
    ({"input_interaction": "bilinear", "interaction_rank": 4}, 0),
    ({"input_interaction": "bilinear", "interaction_rank": 4, "drop_cols": [0]}, 8),
    ({"input_interaction": "bilinear", "interaction_rank": 4, "in_mlp": 8}, 8),
    ({"input_interaction": "future", "interaction_rank": 4}, 8),
])
def test_invalid_modes_are_rejected(extra, d_in):
    with pytest.raises(ValueError, match="input_interaction"):
        ModelConfig(hidden=8, d_in=d_in, extra=extra)


def test_export_rejects_branch_until_cpu_implementation_is_verified(tmp_path):
    with pytest.raises(ValueError, match="input_interaction"):
        export_submission([model("bilinear", 4)], [1.], tmp_path / "submission")


def test_invalid_cli_fails_before_creating_a_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train", "--name", "invalid", "--input-interaction", "bilinear"])
    with pytest.raises(SystemExit) as err:
        main()
    assert err.value.code == 2 and not list(tmp_path.iterdir())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("kind", ["bilinear", "additive"])
def test_training_saves_and_reloads_active_branch(tmp_path, monkeypatch, kind):
    root = harness.synthetic_root(tmp_path)
    records, ck = harness.run(monkeypatch, root, tmp_path / "runs", kind,
                              "--input-interaction", kind, "--interaction-rank", "4")
    assert len(records) == 2
    restored = SeqModel(ModelConfig.from_json(ck["config"]))
    restored.load_state_dict(ck["state_dict"], strict=True)
    assert restored.cfg.extra["input_interaction"] == kind
    assert restored.input_interaction.out.weight.abs().sum() > 0
