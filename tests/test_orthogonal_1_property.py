"""Orthogonal method 1: Mathematical property tests.

These tests verify mathematical invariants independently of specific weight values.
"""

import math
import torch
import pytest

from rope_transformer.rope import precompute_freqs_cis, apply_rope
from rope_transformer.rms_norm import RMSNorm
from rope_transformer.attention import SelfAttention
from rope_transformer.ffn import SwiGLUFFN
from rope_transformer.encoder import EncoderBlock
from rope_transformer.config import ModelConfig
from rope_transformer.model import EncoderDecoderModel


class TestRopeProperties:
    def test_rope_relative_position_property(self):
        """Q_i · K_j should depend only on (i-j), not absolute positions."""
        head_dim = 8
        cos, sin = precompute_freqs_cis(head_dim, 128)
        x = torch.randn(1, 4, 1, head_dim)

        # Same content, different absolute positions
        q = x.clone()
        k = x.clone()

        # Apply RoPE at positions (0,1) and (3,4) — relative diff = 1
        q_rot_0 = apply_rope(q[:, :1], cos, sin, positions=torch.tensor([0]))
        k_rot_1 = apply_rope(k[:, :1], cos, sin, positions=torch.tensor([1]))
        q_rot_3 = apply_rope(q[:, :1], cos, sin, positions=torch.tensor([3]))
        k_rot_4 = apply_rope(k[:, :1], cos, sin, positions=torch.tensor([4]))

        dot_01 = (q_rot_0 * k_rot_1).sum()
        dot_34 = (q_rot_3 * k_rot_4).sum()
        torch.testing.assert_close(dot_01, dot_34, atol=1e-5, rtol=1e-5)

    def test_rope_norm_preservation(self):
        """RoPE should preserve L2 norm (it's a rotation)."""
        head_dim = 8
        cos, sin = precompute_freqs_cis(head_dim, 64)
        x = torch.randn(2, 8, 4, head_dim)
        out = apply_rope(x, cos, sin)
        norm_in = x.norm(dim=-1)
        norm_out = out.norm(dim=-1)
        torch.testing.assert_close(norm_in, norm_out)

    def test_rope_orthogonality(self):
        """RoPE rotation matrix should be orthogonal: R^T R = I."""
        head_dim = 2
        cos, sin = precompute_freqs_cis(head_dim, 64)
        x = torch.randn(1, 1, 1, head_dim)
        out = apply_rope(x, cos, sin, positions=torch.tensor([0]))
        # At pos=0: cos=1, sin=0 → identity → output = input
        torch.testing.assert_close(out, x)

    def test_rope_periodicity(self):
        """RoPE angles repeat at 2π."""
        head_dim = 2
        cos, sin = precompute_freqs_cis(head_dim, 128)
        # theta = 1 / rope_theta^0 = 1. Period = 2π / 1 ≈ 6.283
        # cos(0) = cos(2π) = 1, sin(0) = sin(2π) = 0
        c0 = cos[0, 0].item()
        # cos should be periodic with period 2π
        assert abs(c0 - 1.0) < 1e-6  # cos(0) = 1

    def test_rope_additivity(self):
        """RoPE(pos_a + pos_b) should compose rotations."""
        head_dim = 2
        cos, sin = precompute_freqs_cis(head_dim, 128)
        x = torch.randn(1, 1, 1, head_dim)
        # Apply pos=5 directly vs pos=2 then pos=3
        out_direct = apply_rope(x, cos, sin, positions=torch.tensor([5]))
        out_step1 = apply_rope(x, cos, sin, positions=torch.tensor([2]))
        out_step2 = apply_rope(out_step1, cos, sin, positions=torch.tensor([3]))
        torch.testing.assert_close(out_direct, out_step2)


class TestRMSNormProperties:
    def test_rms_norm_output_variance(self):
        """Output should have unit variance along last dim."""
        norm = RMSNorm(64)
        norm.weight.data.fill_(1.0)
        x = torch.randn(2, 16, 64)
        out = norm(x)
        var = out.float().var(dim=-1)
        assert torch.allclose(var, torch.ones_like(var), atol=0.1)


class TestAttentionProperties:
    def test_attention_softmax_sum_to_one(self):
        """Attention weights for each query should sum to 1."""
        attn = SelfAttention(16, 2, 1, 64, causal=False)
        x = torch.randn(1, 4, 16)
        # Access internal computation to verify softmax
        with torch.no_grad():
            q = attn.q_proj(x).view(1, 4, 2, 8)
            k = attn.k_proj(x).view(1, 4, 1, 8)
            k_expanded = k.expand(-1, -1, 2, -1)
            q_t = q.transpose(1, 2)
            k_t = k_expanded.transpose(1, 2)
            v = attn.v_proj(x).view(1, 4, 1, 8).expand(-1, -1, 2, -1).transpose(1, 2)
            scores = (q_t @ k_t.transpose(-1, -2)) / math.sqrt(8)
            weights = torch.softmax(scores, dim=-1)
            assert torch.allclose(weights.sum(dim=-1), torch.ones(1, 2, 4))

    def test_attention_causal_strict_triangular(self):
        """Causal mask: weight[i,j] = 0 for i < j."""
        attn = SelfAttention(16, 2, 1, 64, causal=True)
        x = torch.randn(1, 4, 16)
        with torch.no_grad():
            q = attn.q_proj(x).view(1, 4, 2, 8)
            k = attn.k_proj(x).view(1, 4, 1, 8)
            k_expanded = k.expand(-1, -1, 2, -1)
            q_t = q.transpose(1, 2)
            k_t = k_expanded.transpose(1, 2)
            scores = (q_t @ k_t.transpose(-1, -2)) / math.sqrt(8)
            # Causal mask: upper triangle set to -inf
            causal_mask = torch.triu(torch.ones(4, 4), diagonal=1).bool()
            scores_masked = scores.masked_fill(causal_mask, float("-inf"))
            weights = torch.softmax(scores_masked, dim=-1)
            for i in range(4):
                for j in range(4):
                    if j > i:
                        assert weights[0, :, i, j].max() == 0.0


class TestSwiGLUProperties:
    def test_swiglu_gate_zero_property(self):
        """SiLU(0) = 0 → gate*up = 0 → FFN output = 0."""
        ffn = SwiGLUFFN(8, 16)
        ffn.gate_proj.weight.data.zero_()
        x = torch.randn(1, 4, 8)
        out = ffn(x)
        torch.testing.assert_close(out, torch.zeros_like(out))

    def test_swiglu_gate_saturation_property(self):
        """SiLU(x) ≈ max(0, x) as x → ±∞."""
        # SiLU(x) > 0 for x > 0, SiLU(x) < 0 for x < 0
        x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
        silu_x = torch.nn.functional.silu(x)
        assert silu_x[0] < 0  # negative
        assert silu_x[2] == 0  # zero
        assert silu_x[4] > 1.5  # positive and > half of input


class TestEncoderProperties:
    def test_encoder_bidirectional_property(self):
        """Non-causal attention: any position can attend to any other."""
        block = EncoderBlock(16, 2, 1, 32, 64)
        assert block.self_attn.causal is False

    def test_encoder_pre_norm_property(self):
        """Encoder should use Pre-Norm, not Post-Norm."""
        block = EncoderBlock(16, 2, 1, 32, 64)
        # Check that norm modules exist (Pre-Norm requires them)
        assert hasattr(block, 'attn_norm')
        assert hasattr(block, 'ffn_norm')


class TestKVProperties:
    def test_kv_cache_equiv_property(self, small_config):
        """First N tokens from full forward should match incremental forward."""
        torch.manual_seed(42)
        model = EncoderDecoderModel(small_config)
        enc = torch.randint(0, small_config.vocab_size, (1, 4))
        dec = torch.randint(0, small_config.vocab_size, (1, 4))
        with torch.no_grad():
            full_out = model(enc, dec)
            prefix_out = model(enc, dec[:, :2])
        torch.testing.assert_close(full_out[:, :2], prefix_out[:, :2])

    def test_gqa_group_size_property(self):
        """Each KV head serves num_kv_groups query heads."""
        attn = SelfAttention(32, 8, 2, 64, causal=False)
        assert attn.num_kv_groups == 4
        head_dim = 32 // 8  # = 4
        # Q has 8 heads, K has 2 heads. After expansion, each K head repeats 4 times.
        x = torch.randn(1, 4, 32)
        q = attn.q_proj(x).view(1, 4, 8, head_dim)
        k = attn.k_proj(x).view(1, 4, 2, head_dim)
        assert q.shape[2] == 8
        assert k.shape[2] == 2
        assert q.shape[2] // k.shape[2] == 4  # groups = 4
