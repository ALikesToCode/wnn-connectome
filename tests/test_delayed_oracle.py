import pytest
import torch

from scripts.delayed_label_oracle import decayed_cumsum, shift, validate_delays


def test_decayed_moments_match_stepwise_across_block_boundaries():
    torch.manual_seed(31)
    v = torch.randn(2, 517, 3, dtype=torch.float64)
    for lam in (0.9, 0.999):
        out, carry = [], torch.zeros(2, 3, dtype=torch.float64)
        for t in range(v.shape[1]):
            carry = lam * carry + v[:, t]
            out.append(carry.clone())
        torch.testing.assert_close(decayed_cumsum(v, lam), torch.stack(out, 1), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("delays,lookahead", [([16], 64), ([-1], 0), ([1], -1), ([], 0)])
def test_reconstruction_cannot_be_used_before_available(delays, lookahead):
    with pytest.raises(ValueError, match="lookahead"):
        validate_delays(delays, lookahead)


def test_declared_legal_delays():
    assert validate_delays([64, 256, 1024], 64) == (64, 256, 1024)
    x = torch.arange(10).reshape(1, 5, 2)
    torch.testing.assert_close(shift(x, 2), torch.cat([torch.zeros_like(x[:, :2]), x[:, :-2]], 1))


def test_delayed_reconstruction_is_prefix_causal_only_after_lookahead():
    torch.manual_seed(32)
    x = torch.randn(2, 40, 2, dtype=torch.float64)
    changed = x.clone()
    changed[:, 20:] += 3

    def corrections(raw, delay):
        labels = 0.5 * (raw + torch.cat([raw[:, 4:], raw[:, -1:].expand(-1, 4, -1)], 1))
        return shift(decayed_cumsum(labels, 0.9), delay)

    for delay in (4, 8):
        torch.testing.assert_close(corrections(x, delay)[:, :20], corrections(changed, delay)[:, :20])
    assert not torch.equal(corrections(x, 2)[:, :20], corrections(changed, 2)[:, :20])
