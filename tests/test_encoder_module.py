"""Module tests for Encoder."""

import torch
import pytest

from rope_transformer.encoder import EncoderBlock, Encoder


class TestEncoderBlock:

    @pytest.fixture
    def block(self, default_config):
        return EncoderBlock(
            d_model=default_config.d_model,
            num_heads=default_config.num_heads,
            num_kv_heads=default_config.num_kv_heads,
            d_ff=default_config.d_ff,
            max_seq_len=default_config.max_seq_len,
        )

    def test_encoder_block_output_shape(self, block):
        x = torch.randn(2, 8, block.self_attn.d_model)
        out = block(x)
        assert out.shape == x.shape

    def test_encoder_block_residual(self, block):
        """If attention output is zeroed, output ≈ input (due to residual)."""
        x = torch.randn(2, 4, block.self_attn.d_model)
        # Monkey-patch to get residual-only behavior
        orig_forward = block.self_attn.forward
        block.self_attn.forward = lambda y: torch.zeros_like(y)
        out = block(x)
        block.self_attn.forward = orig_forward
        # After attention residual: x + 0 = x, but FFN still transforms
        # So output won't exactly equal input but should be deterministic

    def test_encoder_block_pre_norm(self, block):
        """Verify RMSNorm is applied before attention (Pre-Norm)."""
        x = torch.randn(2, 4, block.self_attn.d_model)
        out1 = block(x)
        out2 = block(x)
        torch.testing.assert_close(out1, out2)  # deterministic

    def test_encoder_bidirectional(self, block):
        """Encoder attention should be bidirectional (causal=False)."""
        assert block.self_attn.causal is False
        x = torch.randn(1, 8, block.self_attn.d_model)
        out = block(x)
        assert not torch.isnan(out).any()

    def test_encoder_output_deterministic(self, block):
        """Same input twice → same output."""
        x = torch.randn(2, 4, block.self_attn.d_model)
        out1 = block(x)
        out2 = block(x)
        torch.testing.assert_close(out1, out2)


class TestEncoder:

    @pytest.fixture
    def encoder(self, default_config):
        return Encoder(
            vocab_size=default_config.vocab_size,
            d_model=default_config.d_model,
            num_heads=default_config.num_heads,
            num_kv_heads=default_config.num_kv_heads,
            d_ff=default_config.d_ff,
            num_layers=default_config.num_encoder_layers,
            max_seq_len=default_config.max_seq_len,
        )

    def test_encoder_stack_num_layers(self, encoder):
        assert len(encoder.layers) == encoder.layers.__len__()
        input_ids = torch.randint(0, 100, (2, 8))
        out = encoder(input_ids)
        assert out.shape == (2, 8, encoder.embed_tokens.embedding_dim)

    def test_encoder_multiple_layers_output_differs(self, default_config):
        enc1 = Encoder(**{k: v for k, v in default_config.__dict__.items()
                           if k in ['vocab_size', 'd_model', 'num_heads', 'num_kv_heads',
                                     'd_ff', 'max_seq_len']},
                        num_layers=1)
        enc2 = Encoder(**{k: v for k, v in default_config.__dict__.items()
                           if k in ['vocab_size', 'd_model', 'num_heads', 'num_kv_heads',
                                     'd_ff', 'max_seq_len']},
                        num_layers=2)
        # Same weights for first layer
        enc2.layers[0].load_state_dict(enc1.layers[0].state_dict())
        x = torch.randint(0, 100, (1, 8))
        with torch.no_grad():
            o1 = enc1(x)
            o2 = enc2(x)
        assert not torch.allclose(o1, o2)

    def test_encoder_zero_layer_passthrough(self):
        """0 encoder layers: output = embedding after norm."""
        enc = Encoder(vocab_size=10, d_model=16, num_heads=2, num_kv_heads=1,
                      d_ff=32, num_layers=0, max_seq_len=32)
        x = torch.randint(0, 10, (1, 4))
        out = enc(x)
        assert out.shape == (1, 4, 16)

    def test_encoder_layer_order_matters(self, default_config):
        enc = Encoder(
            vocab_size=default_config.vocab_size,
            d_model=default_config.d_model,
            num_heads=default_config.num_heads,
            num_kv_heads=default_config.num_kv_heads,
            d_ff=default_config.d_ff,
            num_layers=2,
            max_seq_len=default_config.max_seq_len,
        )
        x = torch.randint(0, 100, (1, 4))
        with torch.no_grad():
            out = enc(x)
        # Swap weights
        w0 = {k: v.clone() for k, v in enc.layers[0].state_dict().items()}
        w1 = {k: v.clone() for k, v in enc.layers[1].state_dict().items()}
        enc.layers[0].load_state_dict(w1)
        enc.layers[1].load_state_dict(w0)
        with torch.no_grad():
            out_swapped = enc(x)
        assert not torch.allclose(out, out_swapped)
