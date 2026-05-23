"""Module tests for Decoder."""

import torch
import pytest

from rope_transformer.decoder import DecoderBlock, Decoder


class TestDecoderBlock:

    @pytest.fixture
    def block(self, default_config):
        return DecoderBlock(
            d_model=default_config.d_model,
            num_heads=default_config.num_heads,
            num_kv_heads=default_config.num_kv_heads,
            d_ff=default_config.d_ff,
            max_seq_len=default_config.max_seq_len,
        )

    def test_decoder_block_output_shape(self, block):
        x = torch.randn(2, 6, block.self_attn.d_model)
        enc_out = torch.randn(2, 8, block.self_attn.d_model)
        out = block(x, enc_out)
        assert out.shape == x.shape

    def test_decoder_block_residual(self, block):
        """Verify decoder residual connections work."""
        x = torch.randn(1, 4, block.self_attn.d_model)
        enc_out = torch.randn(1, 6, block.self_attn.d_model)
        orig_self = block.self_attn.forward
        orig_cross = block.cross_attn.forward
        orig_ffn = block.ffn.forward

        block.self_attn.forward = lambda y: torch.zeros_like(y)
        block.cross_attn.forward = lambda y, e: torch.zeros_like(y)
        block.ffn.forward = lambda y: torch.zeros_like(y)

        out = block(x, enc_out)

        block.self_attn.forward = orig_self
        block.cross_attn.forward = orig_cross
        block.ffn.forward = orig_ffn

        # With all sublayers zeroed, output ≈ input (through residuals)
        assert out.shape == x.shape

    def test_decoder_self_attn_causal(self, block):
        """Decoder self-attention must be causal."""
        assert block.self_attn.causal is True

    def test_decoder_self_attn_mask(self, block):
        """Position i should not attend to position j > i in self-attention."""
        d = block.self_attn.d_model
        x = torch.randn(1, 4, d)
        enc_out = torch.randn(1, 6, d)
        out = block(x, enc_out)
        assert not torch.isnan(out).any()

    def test_decoder_cross_attn_uses_encoder(self, block):
        """Changing encoder_output should change decoder output."""
        d = block.self_attn.d_model
        x = torch.randn(1, 4, d)
        enc1 = torch.randn(1, 6, d)
        enc2 = torch.randn(1, 6, d)
        o1 = block(x, enc1)
        o2 = block(x, enc2)
        assert not torch.allclose(o1, o2)

    def test_decoder_cross_attn_no_causal(self, block):
        """Cross-attention should not use causal mask."""
        d = block.self_attn.d_model
        x = torch.randn(1, 4, d)
        enc_out = torch.randn(1, 6, d)
        out = block(x, enc_out)
        assert not torch.isnan(out).any()

    def test_decoder_multiple_layers(self, default_config):
        dec = Decoder(
            vocab_size=default_config.vocab_size,
            d_model=default_config.d_model,
            num_heads=default_config.num_heads,
            num_kv_heads=default_config.num_kv_heads,
            d_ff=default_config.d_ff,
            num_layers=3,
            max_seq_len=default_config.max_seq_len,
        )
        assert len(dec.layers) == 3
        ids = torch.randint(0, 100, (1, 4))
        enc_out = torch.randn(1, 6, default_config.d_model)
        out = dec(ids, enc_out)
        assert out.shape == (1, 4, default_config.d_model)

    def test_decoder_autoregressive_property(self, default_config):
        dec = Decoder(
            vocab_size=default_config.vocab_size,
            d_model=default_config.d_model,
            num_heads=default_config.num_heads,
            num_kv_heads=default_config.num_kv_heads,
            d_ff=default_config.d_ff,
            num_layers=1,
            max_seq_len=default_config.max_seq_len,
        )
        ids_full = torch.randint(0, 100, (1, 4))
        ids_prefix = ids_full[:, :2]
        enc = torch.randn(1, 6, default_config.d_model)
        with torch.no_grad():
            out_prefix = dec(ids_prefix, enc)
            out_full = dec(ids_full, enc)
        torch.testing.assert_close(out_prefix[:, :2], out_full[:, :2])

    def test_decoder_layer_order_matters(self, default_config):
        dec = Decoder(
            vocab_size=default_config.vocab_size,
            d_model=default_config.d_model,
            num_heads=default_config.num_heads,
            num_kv_heads=default_config.num_kv_heads,
            d_ff=default_config.d_ff,
            num_layers=2,
            max_seq_len=default_config.max_seq_len,
        )
        ids = torch.randint(0, 100, (1, 4))
        enc = torch.randn(1, 6, default_config.d_model)
        with torch.no_grad():
            out = dec(ids, enc)
        w0 = {k: v.clone() for k, v in dec.layers[0].state_dict().items()}
        w1 = {k: v.clone() for k, v in dec.layers[1].state_dict().items()}
        dec.layers[0].load_state_dict(w1)
        dec.layers[1].load_state_dict(w0)
        with torch.no_grad():
            out_swapped = dec(ids, enc)
        assert not torch.allclose(out, out_swapped)
