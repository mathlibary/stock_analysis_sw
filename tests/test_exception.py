"""Exception and error handling tests."""

import torch
import pytest

from rope_transformer.config import ModelConfig
from rope_transformer.model import EncoderDecoderModel
from rope_transformer.attention import SelfAttention
from rope_transformer.rope import apply_rope, precompute_freqs_cis


class TestConfigValidation:
    """Config should raise ValueError for invalid parameters."""

    def test_config_d_model_not_divisible_by_num_heads(self):
        with pytest.raises(ValueError):
            ModelConfig(vocab_size=100, d_model=10, num_heads=3, num_kv_heads=1,
                        d_ff=32, num_encoder_layers=1, num_decoder_layers=1,
                        max_seq_len=64)

    def test_config_num_heads_not_divisible_by_num_kv_heads(self):
        with pytest.raises(ValueError):
            ModelConfig(vocab_size=100, d_model=12, num_heads=6, num_kv_heads=4,
                        d_ff=32, num_encoder_layers=1, num_decoder_layers=1,
                        max_seq_len=64)

    def test_config_head_dim_not_even(self):
        with pytest.raises(ValueError):
            ModelConfig(vocab_size=100, d_model=9, num_heads=3, num_kv_heads=3,
                        d_ff=32, num_encoder_layers=1, num_decoder_layers=1,
                        max_seq_len=64)

    def test_config_d_ff_zero_or_negative(self):
        with pytest.raises(ValueError):
            ModelConfig(vocab_size=100, d_model=16, num_heads=4, num_kv_heads=2,
                        d_ff=0, num_encoder_layers=1, num_decoder_layers=1,
                        max_seq_len=64)

    def test_config_num_layers_negative(self):
        with pytest.raises(ValueError):
            ModelConfig(vocab_size=100, d_model=16, num_heads=4, num_kv_heads=2,
                        d_ff=32, num_encoder_layers=-1, num_decoder_layers=1,
                        max_seq_len=64)

    def test_config_vocab_size_zero_or_negative(self):
        with pytest.raises(ValueError):
            ModelConfig(vocab_size=0, d_model=16, num_heads=4, num_kv_heads=2,
                        d_ff=32, num_encoder_layers=1, num_decoder_layers=1,
                        max_seq_len=64)

    def test_config_max_seq_len_zero(self):
        with pytest.raises(ValueError):
            ModelConfig(vocab_size=100, d_model=16, num_heads=4, num_kv_heads=2,
                        d_ff=32, num_encoder_layers=1, num_decoder_layers=1,
                        max_seq_len=0)

    def test_config_rope_theta_negative(self):
        with pytest.raises(ValueError):
            ModelConfig(vocab_size=100, d_model=16, num_heads=4, num_kv_heads=2,
                        d_ff=32, num_encoder_layers=1, num_decoder_layers=1,
                        max_seq_len=64, rope_theta=-1.0)

    def test_config_num_kv_heads_greater_than_num_heads(self):
        """num_kv_heads > num_heads should raise ValueError."""
        with pytest.raises(ValueError):
            ModelConfig(vocab_size=100, d_model=16, num_heads=4, num_kv_heads=8,
                        d_ff=32, num_encoder_layers=1, num_decoder_layers=1,
                        max_seq_len=64)

    def test_config_num_encoder_layers_zero_valid(self):
        """num_encoder_layers=0 should be valid (passthrough encoder)."""
        cfg = ModelConfig(vocab_size=100, d_model=16, num_heads=4, num_kv_heads=2,
                          d_ff=32, num_encoder_layers=0, num_decoder_layers=0,
                          max_seq_len=64)
        assert cfg.num_encoder_layers == 0
        assert cfg.num_decoder_layers == 0


class TestInputValidation:
    """Invalid inputs should raise errors or produce defined behavior."""

    def test_input_ids_out_of_vocab_range(self, default_config):
        model = EncoderDecoderModel(default_config)
        enc = torch.tensor([[0, default_config.vocab_size, 1, 2]], dtype=torch.long)  # out of range
        dec = torch.randint(0, default_config.vocab_size, (1, 4))
        with pytest.raises((RuntimeError, IndexError, ValueError)):
            try:
                _ = model(enc, dec)
            except RuntimeError as e:
                if "index" in str(e).lower() or "out of" in str(e).lower():
                    raise
                raise  # it's still a RuntimeError for embedding

    def test_input_ids_negative(self, default_config):
        model = EncoderDecoderModel(default_config)
        enc = torch.tensor([[0, -1, 1, 2]])  # negative
        dec = torch.randint(0, default_config.vocab_size, (1, 4))
        with pytest.raises((RuntimeError, IndexError)):
            _ = model(enc, dec)

    def test_mismatched_batch_size_encoder_decoder(self, default_config):
        model = EncoderDecoderModel(default_config)
        enc = torch.randint(0, default_config.vocab_size, (2, 4))
        dec = torch.randint(0, default_config.vocab_size, (3, 4))
        with pytest.raises((RuntimeError, ValueError)):
            _ = model(enc, dec)

    def test_mismatched_d_model_cross_attention(self):
        ca = SelfAttention(32, 4, 2, 64, causal=True)
        x = torch.randn(1, 4, 16)  # wrong d_model
        with pytest.raises(RuntimeError):
            _ = ca(x)


class TestNaNInfInput:
    """NaN/Inf in inputs should propagate or raise."""

    def test_forward_with_nan_input(self, small_config):
        model = EncoderDecoderModel(small_config)
        enc = torch.randn(1, 4).long().clamp(0, small_config.vocab_size - 1)
        emb = model.encoder.embed_tokens(enc)
        emb[0, 0, 0] = float("nan")
        # Feed NaN through encoder manually
        x = emb
        for layer in model.encoder.layers:
            x = layer(x)
        x = model.encoder.norm(x)
        assert torch.isnan(x).any()  # NaN should propagate

    def test_forward_with_inf_input(self, small_config):
        model = EncoderDecoderModel(small_config)
        enc = torch.randn(1, 4).long().clamp(0, small_config.vocab_size - 1)
        emb = model.encoder.embed_tokens(enc)
        emb[0, 0, 0] = float("inf")
        x = emb
        for layer in model.encoder.layers:
            x = layer(x)
        x = model.encoder.norm(x)
        assert torch.isinf(x).any() or torch.isnan(x).any()

    def test_generate_zero_max_new_tokens(self, small_config):
        model = EncoderDecoderModel(small_config)
        enc = torch.randint(0, small_config.vocab_size, (1, 4))
        dec = torch.randint(0, small_config.vocab_size, (1, 2))
        gen = model.generate(enc, dec, max_new_tokens=0)
        assert gen.shape[1] == 2

    def test_empty_encoder_layers(self):
        """Model with 0 encoder and decoder layers should work."""
        config = ModelConfig(vocab_size=100, d_model=16, num_heads=2, num_kv_heads=1,
                             d_ff=16, num_encoder_layers=0, num_decoder_layers=0,
                             max_seq_len=32)
        model = EncoderDecoderModel(config)
        enc = torch.randint(0, 100, (1, 4))
        dec = torch.randint(0, 100, (1, 4))
        with torch.no_grad():
            logits = model(enc, dec)
        assert logits.shape == (1, 4, 100)

    def test_mismatched_encoder_decoder_dims(self, small_config):
        """Encoder output with wrong d_model should fail in decoder."""
        from rope_transformer.decoder import Decoder
        dec = Decoder(vocab_size=100, d_model=32, num_heads=4, num_kv_heads=2,
                      d_ff=64, num_layers=1, max_seq_len=32)
        ids = torch.randint(0, 100, (1, 4))
        # Pass encoder output with wrong last dim
        enc_out = torch.randn(1, 4, 16)  # wrong d_model
        with pytest.raises(RuntimeError):
            _ = dec(ids, enc_out)
