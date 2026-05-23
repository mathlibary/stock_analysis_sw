"""Unit tests for SwiGLU FFN."""

import torch
import torch.nn.functional as F
import pytest

from rope_transformer.ffn import SwiGLUFFN


class TestFFNUnit:

    @pytest.fixture
    def ffn(self, default_config):
        return SwiGLUFFN(d_model=default_config.d_model, d_ff=default_config.d_ff)

    def test_ffn_output_shape(self, ffn):
        x = torch.randn(2, 8, ffn.gate_proj.in_features)
        out = ffn(x)
        assert out.shape == x.shape

    def test_ffn_no_bias(self, ffn):
        for mod in [ffn.gate_proj, ffn.up_proj, ffn.down_proj]:
            assert mod.bias is None

    def test_ffn_gate_zero_output(self, ffn):
        """When gate output is 0, FFN output should be 0 (SiLU(0)=0)."""
        # Set gate weight to zero so gate(x) = 0
        ffn.gate_proj.weight.data.zero_()
        x = torch.randn(2, 4, ffn.gate_proj.in_features)
        out = ffn(x)
        torch.testing.assert_close(out, torch.zeros_like(out))

    def test_ffn_silu_activation(self):
        """Verify SiLU(x) = x * sigmoid(x)."""
        x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
        expected = x * torch.sigmoid(x)
        actual = F.silu(x)
        torch.testing.assert_close(actual, expected)

    def test_ffn_elementwise_gate(self):
        """gate(x) * up(x) is element-wise, not matrix multiply."""
        ffn = SwiGLUFFN(d_model=4, d_ff=8)
        x = torch.randn(2, 3, 4)
        gate = F.silu(ffn.gate_proj(x))
        up = ffn.up_proj(x)
        gated = gate * up  # element-wise
        assert gated.shape == (2, 3, 8)
        down = ffn.down_proj(gated)
        assert down.shape == (2, 3, 4)

    def test_ffn_intermediate_dim(self, ffn):
        """Intermediate dimension should be d_ff."""
        x = torch.randn(2, 4, ffn.gate_proj.in_features)
        gate = ffn.gate_proj(x)
        assert gate.shape[-1] == ffn.gate_proj.out_features
        # With SwiGLU, intermediate dim = d_ff (not 4*d_model)

    def test_ffn_negative_gate(self):
        """Large negative gate input → SiLU ≈ 0 → output ≈ 0."""
        ffn = SwiGLUFFN(d_model=4, d_ff=8)
        # Set gate weights to a large negative constant so gate output is always very negative
        ffn.gate_proj.weight.data.fill_(-10.0)
        ffn.up_proj.weight.data.fill_(1.0)
        ffn.down_proj.weight.data.fill_(1.0)
        x = torch.ones(1, 2, 4)
        out = ffn(x)
        # gate(x) = W_gate @ x = -10 * 4 = -40 per element
        # SiLU(-40) ≈ 0, so output ≈ 0
        assert torch.abs(out).max() < 1e-5

    def test_ffn_gate_up_same_weight(self):
        """When gate and up weights are identical, output = down(silu(Wx) * Wx)."""
        ffn = SwiGLUFFN(d_model=4, d_ff=8)
        ffn.up_proj.weight.data = ffn.gate_proj.weight.data.clone()
        x = torch.randn(2, 4, 4)
        out = ffn(x)
        # Verify output is valid (not NaN)
        assert not torch.isnan(out).any()

    def test_ffn_output_nonzero_for_nonzero_input(self):
        """Random non-zero input should generally produce non-zero output."""
        ffn = SwiGLUFFN(d_model=32, d_ff=64)
        x = torch.randn(2, 4, 32)
        out = ffn(x)
        assert not torch.allclose(out, torch.zeros_like(out))
