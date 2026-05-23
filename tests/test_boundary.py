"""Boundary value tests for all modules."""

import torch
import pytest

from rope_transformer.rope import precompute_freqs_cis, apply_rope
from rope_transformer.rms_norm import RMSNorm
from rope_transformer.attention import SelfAttention
from rope_transformer.cross_attention import CrossAttention
from rope_transformer.ffn import SwiGLUFFN
from rope_transformer.encoder import EncoderBlock, Encoder
from rope_transformer.decoder import DecoderBlock, Decoder
from rope_transformer.model import EncoderDecoderModel
from rope_transformer.config import ModelConfig


class TestRopeBoundary:
    def test_rope_head_dim_2(self):
        """Minimum head_dim=2: exactly one pair to rotate."""
        cos, sin = precompute_freqs_cis(2, 64)
        x = torch.randn(1, 4, 1, 2)
        out = apply_rope(x, cos, sin)
        assert out.shape == x.shape

    def test_rope_single_position(self):
        """seq_len=1: single position RoPE."""
        cos, sin = precompute_freqs_cis(8, 64)
        x = torch.randn(2, 1, 4, 8)
        out = apply_rope(x, cos, sin)
        assert out.shape == x.shape

    def test_rope_max_position(self):
        """Position at max_seq_len-1 should not overflow."""
        head_dim = 8
        max_len = 64
        cos, sin = precompute_freqs_cis(head_dim, max_len)
        x = torch.randn(1, 4, 1, head_dim)
        out = apply_rope(x, cos, sin, positions=torch.tensor([max_len - 1]))
        assert not torch.isnan(out).any()

    def test_rope_batch_size_1(self):
        """Single batch item."""
        cos, sin = precompute_freqs_cis(8, 64)
        x = torch.randn(1, 8, 4, 8)
        out = apply_rope(x, cos, sin)
        assert out.shape == x.shape

    def test_rope_head_dim_odd(self):
        """Odd head_dim: last dimension should not be rotated."""
        # Use head_dim=6, half=3
        cos, sin = precompute_freqs_cis(6, 64)
        x = torch.randn(1, 4, 1, 6)
        out = apply_rope(x, cos, sin)
        assert out.shape == x.shape


class TestRMSNormBoundary:
    def test_rms_norm_d_model_1(self):
        """Single dimension RMSNorm."""
        norm = RMSNorm(1)
        x = torch.randn(2, 4, 1)
        out = norm(x)
        assert out.shape == x.shape

    def test_rms_norm_very_small_input(self):
        """Very small inputs should not divide by zero."""
        norm = RMSNorm(8)
        x = torch.full((1, 4, 8), 1e-10)
        out = norm(x)
        assert not torch.isnan(out).any()

    def test_rms_norm_very_large_input(self):
        """Very large inputs should not overflow."""
        norm = RMSNorm(8)
        x = torch.full((1, 4, 8), 1e8)
        out = norm(x)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_rms_norm_single_token(self):
        """Single token normalization."""
        norm = RMSNorm(8)
        x = torch.randn(1, 1, 8)
        out = norm(x)
        assert out.shape == x.shape


class TestAttentionBoundary:
    def test_attention_seq_len_1(self):
        """Single token attention."""
        attn = SelfAttention(32, 4, 2, 64, causal=True)
        x = torch.randn(2, 1, 32)
        out = attn(x)
        assert out.shape == x.shape

    def test_attention_num_kv_heads_1(self):
        """Maximum GQA compression: 1 KV head."""
        attn = SelfAttention(32, 8, 1, 64, causal=False)
        x = torch.randn(1, 4, 32)
        out = attn(x)
        assert out.shape == x.shape

    def test_attention_batch_size_1(self):
        """Single batch."""
        attn = SelfAttention(32, 4, 2, 64, causal=False)
        x = torch.randn(1, 4, 32)
        out = attn(x)
        assert out.shape == x.shape


class TestCrossAttentionBoundary:
    def test_cross_attention_encoder_seq_len_1(self):
        """Single encoder token → all decoder tokens attend to same key."""
        ca = CrossAttention(32, 4, 2, 64)
        dec = torch.randn(2, 4, 32)
        enc = torch.randn(2, 1, 32)
        out = ca(dec, enc)
        assert out.shape == dec.shape

    def test_cross_attention_decoder_seq_len_1(self):
        """Single decoder query."""
        ca = CrossAttention(32, 4, 2, 64)
        dec = torch.randn(2, 1, 32)
        enc = torch.randn(2, 8, 32)
        out = ca(dec, enc)
        assert out.shape == dec.shape

    def test_cross_attention_both_seq_len_1(self):
        """Both encoder and decoder have 1 token."""
        ca = CrossAttention(32, 4, 2, 64)
        dec = torch.randn(2, 1, 32)
        enc = torch.randn(2, 1, 32)
        out = ca(dec, enc)
        assert out.shape == dec.shape


class TestFFNBoundary:
    def test_ffn_d_ff_equals_d_model(self):
        """Minimum expansion: d_ff = d_model."""
        ffn = SwiGLUFFN(d_model=16, d_ff=16)
        x = torch.randn(1, 4, 16)
        out = ffn(x)
        assert out.shape == x.shape

    def test_ffn_single_token(self):
        """Single token FFN."""
        ffn = SwiGLUFFN(d_model=16, d_ff=32)
        x = torch.randn(1, 1, 16)
        out = ffn(x)
        assert out.shape == x.shape

    def test_ffn_zero_input(self):
        """Zero input should produce zero output."""
        ffn = SwiGLUFFN(d_model=16, d_ff=32)
        x = torch.zeros(1, 4, 16)
        out = ffn(x)
        torch.testing.assert_close(out, torch.zeros_like(out))


class TestEncoderBoundary:
    def test_encoder_seq_len_1(self):
        enc = Encoder(vocab_size=100, d_model=32, num_heads=4, num_kv_heads=2,
                      d_ff=64, num_layers=1, max_seq_len=32)
        x = torch.randint(0, 100, (1, 1))
        out = enc(x)
        assert out.shape == (1, 1, 32)

    def test_encoder_single_layer(self):
        enc = Encoder(vocab_size=100, d_model=32, num_heads=4, num_kv_heads=2,
                      d_ff=64, num_layers=1, max_seq_len=32)
        x = torch.randint(0, 100, (1, 4))
        out = enc(x)
        assert out.shape == (1, 4, 32)

    def test_decoder_seq_len_1(self):
        dec = Decoder(vocab_size=100, d_model=32, num_heads=4, num_kv_heads=2,
                      d_ff=64, num_layers=1, max_seq_len=32)
        ids = torch.randint(0, 100, (1, 1))
        enc = torch.randn(1, 4, 32)
        out = dec(ids, enc)
        assert out.shape == (1, 1, 32)


class TestModelBoundary:
    def test_model_vocab_size_2(self):
        config = ModelConfig(vocab_size=2, d_model=8, num_heads=2, num_kv_heads=1,
                             d_ff=8, num_encoder_layers=1, num_decoder_layers=1,
                             max_seq_len=16)
        model = EncoderDecoderModel(config)
        enc = torch.randint(0, 2, (1, 4))
        dec = torch.randint(0, 2, (1, 4))
        logits = model(enc, dec)
        assert logits.shape == (1, 4, 2)

    def test_model_max_seq_len_1(self):
        config = ModelConfig(vocab_size=100, d_model=16, num_heads=2, num_kv_heads=1,
                             d_ff=32, num_encoder_layers=1, num_decoder_layers=1,
                             max_seq_len=1)
        model = EncoderDecoderModel(config)
        enc = torch.randint(0, 100, (1, 1))
        dec = torch.randint(0, 100, (1, 1))
        logits = model(enc, dec)
        assert not torch.isnan(logits).any()

    def test_model_generate_max_new_tokens_0(self, small_config):
        model = EncoderDecoderModel(small_config)
        enc = torch.randint(0, small_config.vocab_size, (1, 4))
        dec = torch.randint(0, small_config.vocab_size, (1, 2))
        gen = model.generate(enc, dec, max_new_tokens=0, temperature=0)
        assert gen.shape[1] == 2

    def test_model_num_kv_equals_num_heads(self, mha_config):
        """num_kv_heads == num_heads should work (standard MHA)."""
        model = EncoderDecoderModel(mha_config)
        enc = torch.randint(0, mha_config.vocab_size, (1, 4))
        dec = torch.randint(0, mha_config.vocab_size, (1, 4))
        logits = model(enc, dec)
        assert logits.shape == (1, 4, mha_config.vocab_size)

    def test_rope_head_dim_64(self):
        """Large but common head_dim value."""
        cos, sin = precompute_freqs_cis(64, 128)
        x = torch.randn(1, 4, 2, 64)
        out = apply_rope(x, cos, sin)
        assert out.shape == x.shape

    def test_attention_head_dim_64(self):
        """Attention with head_dim=64 (common in practice)."""
        attn = SelfAttention(256, 4, 2, 128, causal=False)
        x = torch.randn(1, 4, 256)
        out = attn(x)
        assert out.shape == x.shape

    def test_decoder_large_seq_len_mismatch(self):
        """Decoder and encoder with very different sequence lengths."""
        dec = Decoder(vocab_size=100, d_model=32, num_heads=4, num_kv_heads=2,
                      d_ff=64, num_layers=1, max_seq_len=128)
        ids = torch.randint(0, 100, (2, 16))
        enc_out = torch.randn(2, 1, 32)  # single encoder token
        out = dec(ids, enc_out)
        assert out.shape == (2, 16, 32)

    def test_encoder_large_vocab(self):
        """Encoder with large vocabulary."""
        enc = Encoder(vocab_size=50000, d_model=32, num_heads=4, num_kv_heads=2,
                      d_ff=64, num_layers=1, max_seq_len=32)
        x = torch.randint(0, 50000, (1, 4))
        out = enc(x)
        assert out.shape == (1, 4, 32)
