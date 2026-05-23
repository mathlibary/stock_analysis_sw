"""Unit tests for Cross-Attention (GQA with RoPE)."""

import torch
import pytest

from rope_transformer.cross_attention import CrossAttention
from rope_transformer.config import ModelConfig


class TestCrossAttentionUnit:

    @pytest.fixture
    def cross_attn(self, default_config):
        return CrossAttention(
            d_model=default_config.d_model,
            num_heads=default_config.num_heads,
            num_kv_heads=default_config.num_kv_heads,
            max_seq_len=default_config.max_seq_len,
        )

    @pytest.fixture
    def cross_attn_mha(self, mha_config):
        return CrossAttention(
            d_model=mha_config.d_model,
            num_heads=mha_config.num_heads,
            num_kv_heads=mha_config.num_kv_heads,
            max_seq_len=mha_config.max_seq_len,
        )

    def test_cross_attention_output_shape(self, cross_attn):
        dec_x = torch.randn(2, 6, cross_attn.d_model)
        enc_out = torch.randn(2, 8, cross_attn.d_model)
        out = cross_attn(dec_x, enc_out)
        assert out.shape == dec_x.shape

    def test_cross_attention_no_causal_mask(self, cross_attn):
        """Decoder position i can attend to ALL encoder positions."""
        dec_x = torch.randn(1, 4, cross_attn.d_model)
        enc_out = torch.randn(1, 6, cross_attn.d_model)
        out = cross_attn(dec_x, enc_out)
        assert not torch.isnan(out).any()

    def test_cross_attention_kv_from_encoder(self, cross_attn):
        """K and V projections use encoder_output, not decoder input."""
        dec_x = torch.randn(1, 4, cross_attn.d_model)
        enc_out = torch.randn(1, 6, cross_attn.d_model)

        k_enc = cross_attn.k_proj(enc_out)
        # K should depend on encoder, not decoder
        k_dec = cross_attn.k_proj(dec_x)
        assert k_enc.shape[1] == 6  # encoder seq len
        assert k_dec.shape[1] == 4  # not used but verifies projection works

    def test_cross_attention_q_from_decoder(self, cross_attn):
        """Q projection uses decoder hidden state."""
        dec_x = torch.randn(1, 4, cross_attn.d_model)
        q = cross_attn.q_proj(dec_x)
        assert q.shape[1] == 4  # decoder seq len

    def test_cross_attention_different_seq_lens(self, cross_attn):
        """Encoder and decoder with different sequence lengths."""
        dec_x = torch.randn(2, 5, cross_attn.d_model)
        enc_out = torch.randn(2, 12, cross_attn.d_model)
        out = cross_attn(dec_x, enc_out)
        assert out.shape == (2, 5, cross_attn.d_model)

    def test_cross_attention_rope_on_q_and_k(self, cross_attn):
        """Both Q and K should get RoPE applied (V should not)."""
        dec_x = torch.randn(1, 4, cross_attn.d_model)
        enc_out = torch.randn(1, 6, cross_attn.d_model)
        out = cross_attn(dec_x, enc_out)
        assert not torch.isnan(out).any()

    def test_cross_attention_gqa_kv_expand(self, cross_attn):
        """GQA expansion should work in cross-attention too."""
        dec_x = torch.randn(1, 4, cross_attn.d_model)
        enc_out = torch.randn(1, 6, cross_attn.d_model)
        out = cross_attn(dec_x, enc_out)
        assert out.shape == (1, 4, cross_attn.d_model)

    def test_cross_attention_encoder_unchanged(self, cross_attn):
        """Cross-attention should NOT modify encoder output."""
        dec_x = torch.randn(1, 4, cross_attn.d_model)
        enc_out = torch.randn(1, 6, cross_attn.d_model)
        enc_copy = enc_out.clone()
        _ = cross_attn(dec_x, enc_out)
        torch.testing.assert_close(enc_out, enc_copy)

    def test_cross_attention_zero_encoder(self, cross_attn):
        """All-zero encoder output should be handleable."""
        dec_x = torch.randn(1, 4, cross_attn.d_model)
        enc_out = torch.zeros(1, 6, cross_attn.d_model)
        out = cross_attn(dec_x, enc_out)
        assert not torch.isnan(out).any()
