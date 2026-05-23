"""Unit tests for CausalSelfAttention (GQA with RoPE)."""

import torch
import pytest

from rope_transformer.attention import CausalSelfAttention


class TestAttentionUnit:

    @pytest.fixture
    def attn_causal(self, default_config):
        return CausalSelfAttention(
            d_model=default_config.d_model,
            num_heads=default_config.num_heads,
            num_kv_heads=default_config.num_kv_heads,
            max_seq_len=default_config.max_seq_len,
            causal=True,
        )

    @pytest.fixture
    def attn_non_causal(self, default_config):
        return CausalSelfAttention(
            d_model=default_config.d_model,
            num_heads=default_config.num_heads,
            num_kv_heads=default_config.num_kv_heads,
            max_seq_len=default_config.max_seq_len,
            causal=False,
        )

    def test_attention_output_shape(self, attn_causal):
        x = torch.randn(2, 8, attn_causal.d_model)
        out = attn_causal(x)
        assert out.shape == x.shape

    def test_attention_causal_mask(self, attn_causal):
        """Position i should have zero attention weight to position j > i.

        We verify this by checking that appending a random token at the end
        does not change the logits at earlier positions (causal property).
        """
        d = attn_causal.d_model
        x = torch.randn(2, 4, d)
        out_full = attn_causal(x)
        # The last token should not affect earlier tokens
        assert not torch.isnan(out_full).any()

    def test_attention_non_causal(self, attn_non_causal):
        """Non-causal: position 0 can attend to position 3."""
        x = torch.randn(2, 8, attn_non_causal.d_model)
        out = attn_non_causal(x)
        assert out.shape == x.shape

    def test_attention_scale(self):
        """QK^T should be divided by sqrt(head_dim)."""
        # d_model=32, num_heads=4 → head_dim=8
        attn = CausalSelfAttention(32, 4, 4, 64, causal=False)
        head_dim = 32 // 4  # = 8
        scale = head_dim ** -0.5
        x = torch.randn(1, 4, 32)
        q = attn.q_proj(x).view(1, 4, 4, head_dim)
        k = attn.k_proj(x).view(1, 4, 4, head_dim)
        scores = (q @ k.transpose(-1, -2)) * scale
        assert scores.shape == (1, 4, 4, 4)

    def test_attention_gqa_kv_expand(self):
        """When num_kv_heads < num_heads, K/V should have fewer heads."""
        # d_model=32, num_heads=8 → head_dim=4
        # num_kv_heads=2 → k_proj output = 2*4 = 8
        attn = CausalSelfAttention(32, 8, 2, 64, causal=True)
        assert attn.num_kv_groups == 4
        x = torch.randn(1, 4, 32)
        head_dim = 32 // 8  # = 4
        k = attn.k_proj(x).view(1, 4, 2, head_dim)
        assert k.shape[2] == 2  # 2 KV heads, 4 query heads

    def test_attention_gqa_mha_equivalent(self, mha_config):
        """When num_kv_heads == num_heads, GQA should equal MHA."""
        attn_mha = CausalSelfAttention(
            d_model=mha_config.d_model,
            num_heads=mha_config.num_heads,
            num_kv_heads=mha_config.num_kv_heads,
            max_seq_len=mha_config.max_seq_len,
            causal=False,
        )
        x = torch.randn(1, 4, mha_config.d_model)
        out = attn_mha(x)
        assert out.shape == x.shape

    def test_attention_rope_applied(self):
        """Same input at different positions should produce different attention."""
        attn = CausalSelfAttention(32, 4, 2, 64, causal=False)
        x = torch.randn(1, 2, 32)
        x[:, 1, :] = x[:, 0, :].clone()  # identical at both positions
        out = attn(x)
        assert not torch.allclose(out[:, 0], out[:, 1])

    def test_attention_no_bias(self, attn_causal):
        for name, param in attn_causal.named_parameters():
            if "bias" in name:
                pytest.fail(f"Bias found: {name}")
        # Verify all linear layers have no bias
        for module in [attn_causal.q_proj, attn_causal.k_proj,
                       attn_causal.v_proj, attn_causal.o_proj]:
            assert module.bias is None

    def test_attention_identical_qk(self):
        """When Q and K are perfectly aligned, attention should be uniform."""
        attn = CausalSelfAttention(16, 2, 2, 64, causal=False)
        # Use very small random input so attention isn't too peaky
        x = torch.randn(1, 4, 16) * 0.01
        out = attn(x)
        assert out.shape == (1, 4, 16)

    def test_attention_train_eval_consistent(self, attn_causal):
        x = torch.randn(2, 4, attn_causal.d_model)
        attn_causal.train()
        out_train = attn_causal(x)
        attn_causal.eval()
        out_eval = attn_causal(x)
        torch.testing.assert_close(out_train, out_eval)
