"""--in-squash bounds the standardized inputs before the input layer; export refuses it until the CPU engine has it."""
import pytest
import torch

from connectome import export
from connectome.model import ModelConfig, SeqModel, squash_inputs


def test_rejects_unknown_mode():
    with pytest.raises(ValueError):
        ModelConfig(extra={"in_squash": "tanh"})


@pytest.mark.parametrize("mode", ["asinh", "clip8"])
def test_input_layer_sees_squashed_standardized_features(mode):
    torch.manual_seed(0)
    m = SeqModel(ModelConfig(hidden=16, d_in=8, extra={"in_squash": mode})).eval()
    m.feat_std.fill_(0.01)                       # standardized values far beyond 8
    x = torch.randn(2, 30, 112)
    seen = []
    m.inp.register_forward_pre_hook(lambda mod, args: seen.append(args[0].detach().clone()))
    with torch.no_grad():
        m(x)
    f, _ = m.features(x, m.init_feat_state(x[:, 0]))
    u = (f - m.feat_mean) / m.feat_std
    torch.testing.assert_close(seen[0], squash_inputs(u, mode))
    assert seen[0].abs().max() <= (8.0 if mode == "clip8" else torch.asinh(u.abs().max()))
    assert u.abs().max() > 50


def test_default_is_identity():
    u = torch.linspace(-300, 300, 7)
    torch.testing.assert_close(squash_inputs(u, ""), u)


def test_export_refuses_squash():
    m = SeqModel(ModelConfig(hidden=16, d_in=8, extra={"in_squash": "asinh"}))
    state = {k: v.detach().numpy() for k, v in m.state_dict().items()}
    with pytest.raises(ValueError, match="in_squash"):
        export._validate(m.cfg, state)
