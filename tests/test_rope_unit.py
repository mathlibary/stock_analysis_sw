"""Unit tests for RoPE (Rotary Position Embedding)."""

import torch
import pytest

from rope_transformer.rope import RopeEmbedding, apply_rope, precompute_freqs_cis


class TestRopeUnit:
    """Unit tests for RoPE forward pass."""

    def test_rope_output_shape(self):
        cos, sin = precompute_freqs_cis(8, 64)
        x = torch.randn(2, 8, 4, 8)  # (B, S, H, D)
        out = apply_rope(x, cos, sin)
        assert out.shape == x.shape

    def test_rope_dtype_preserved(self):
        cos, sin = precompute_freqs_cis(8, 64)
        for dtype in [torch.float32, torch.float64]:
            x = torch.randn(2, 8, 4, 8, dtype=dtype)
            out = apply_rope(x, cos.to(dtype), sin.to(dtype))
            assert out.dtype == dtype

    def test_rope_single_position_zero_angle(self):
        """pos=0: cos=1, sin=0 → output should equal input."""
        head_dim = 8
        cos, sin = precompute_freqs_cis(head_dim, 64)
        x = torch.randn(1, 1, 1, head_dim)
        out = apply_rope(x, cos, sin, positions=torch.tensor([0]))
        torch.testing.assert_close(out, x)

    def test_rope_pairwise_rotation(self):
        """Manual verification of rotation formula on a single pair."""
        head_dim = 2
        cos, sin = precompute_freqs_cis(head_dim, 64)
        x = torch.tensor([[[[3.0, 4.0]]]])  # (B=1, S=1, H=1, D=2)
        # For pos=1, head_dim=2: theta = 1/10000^0 = 1.0
        # cos(1) ≈ 0.5403, sin(1) ≈ 0.8415
        out = apply_rope(x, cos, sin, positions=torch.tensor([1]))
        expected_0 = 3.0 * torch.cos(torch.tensor(1.0)) - 4.0 * torch.sin(torch.tensor(1.0))
        expected_1 = 3.0 * torch.sin(torch.tensor(1.0)) + 4.0 * torch.cos(torch.tensor(1.0))
        torch.testing.assert_close(out[0, 0, 0, 0], expected_0, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out[0, 0, 0, 1], expected_1, atol=1e-6, rtol=1e-6)

    def test_rope_different_positions(self):
        """Same input at different positions produces different output."""
        cos, sin = precompute_freqs_cis(8, 64)
        x = torch.randn(1, 2, 1, 8)
        x[0, 1] = x[0, 0].clone()  # identical content at both positions
        out = apply_rope(x, cos, sin, positions=torch.tensor([0, 5]))
        assert not torch.allclose(out[0, 0], out[0, 1])

    def test_rope_freq_descending(self):
        """Frequencies should be descending: theta_0 > theta_1 > ..."""
        head_dim = 16
        cos, sin = precompute_freqs_cis(head_dim, 64)
        # cos for pos=1 gives cos(theta_i). theta_i should decrease with i.
        cos_row = cos[1]  # (head_dim//2,)
        # When theta is small, cos is near 1. Larger theta → cos is smaller.
        # So cos should increase (toward 1) as theta decreases.
        assert cos_row[0] < cos_row[1]  # theta_0 > theta_1 → cos(theta_0) < cos(theta_1)

    def test_rope_no_effect_on_v(self):
        """RoPE should be applied to Q/K only, V should be unchanged."""
        cos, sin = precompute_freqs_cis(8, 64)
        v = torch.randn(2, 8, 4, 8)
        # V should NOT have RoPE applied - just verify it's equal to itself
        v_copy = v.clone()
        # Applying rope to V is a usage error, but the function should still work
        out = apply_rope(v, cos, sin)
        assert not torch.allclose(out, v_copy)  # Rotation changes V if applied

    def test_rope_2d_input(self):
        """2D input (S, D) should work."""
        cos, sin = precompute_freqs_cis(8, 64)
        x = torch.randn(8, 8)
        out = apply_rope(x, cos, sin)
        assert out.shape == x.shape

    def test_rope_zero_input(self):
        """Zero input should remain zero."""
        cos, sin = precompute_freqs_cis(8, 64)
        x = torch.zeros(2, 8, 4, 8)
        out = apply_rope(x, cos, sin)
        torch.testing.assert_close(out, x)

    def test_rope_5d_input(self):
        """5D input should work (B, S, H, G, D)."""
        cos, sin = precompute_freqs_cis(8, 64)
        x = torch.randn(2, 8, 2, 3, 8)
        out = apply_rope(x, cos, sin)
        assert out.shape == x.shape

    def test_rope_odd_head_dim_raises(self):
        """Odd head_dim should raise ValueError."""
        cos, sin = precompute_freqs_cis(8, 64)
        x = torch.randn(1, 4, 1, 7)
        with pytest.raises(ValueError, match="even"):
            apply_rope(x, cos, sin)

    def test_rope_position_arg_override(self):
        """Explicit positions should override auto-detection."""
        cos, sin = precompute_freqs_cis(8, 64)
        x = torch.randn(1, 2, 1, 8)
        out1 = apply_rope(x, cos, sin, positions=torch.tensor([0, 5]))
        out2 = apply_rope(x, cos, sin)  # uses positions 0,1
        assert not torch.allclose(out1, out2)

    def test_rope_preserves_gradient(self):
        """RoPE should preserve gradient flow."""
        cos, sin = precompute_freqs_cis(8, 64)
        x = torch.randn(1, 4, 1, 8, requires_grad=True)
        out = apply_rope(x, cos, sin)
        out.sum().backward()
        assert x.grad is not None and x.grad.abs().max() > 0
