"""Orthogonal method 4: Fixed golden data regression tests.

Golden data is generated ONCE and committed to git. Each CI run loads
the golden data and compares against current implementation output.
"""

import os
import torch
import pytest

from rope_transformer.rope import RopeEmbedding
from rope_transformer.rms_norm import RMSNorm
from rope_transformer.attention import CausalSelfAttention
from rope_transformer.cross_attention import CrossAttention
from rope_transformer.ffn import SwiGLUFFN
from rope_transformer.encoder import Encoder
from rope_transformer.decoder import Decoder
from rope_transformer.model import EncoderDecoderModel
from rope_transformer.config import ModelConfig
from rope_transformer_gpu.model_gpu import EncoderDecoderModelGPU


GOLDEN_DIR = os.path.join(os.path.dirname(__file__), "golden_data")


class TestGoldenData:

    def _load_golden(self, name):
        path = os.path.join(GOLDEN_DIR, name)
        if not os.path.exists(path):
            pytest.skip(f"Golden file {name} not found. Run generate_golden.py first.")
        return torch.load(path, map_location="cpu", weights_only=False)

    def test_rope_golden(self):
        g = self._load_golden("rope_golden.pt")
        rope = RopeEmbedding(g["cos"].shape[-1] * 2, 64)
        rope.cos.copy_(g["cos"])
        rope.sin.copy_(g["sin"])
        with torch.no_grad():
            out = rope(g["x"])
        torch.testing.assert_close(out, g["expected_output"])

    def test_rms_norm_golden(self):
        g = self._load_golden("rms_norm_golden.pt")
        d = g["state_dict"]["weight"].shape[0]
        rms = RMSNorm(d)
        rms.load_state_dict(g["state_dict"])
        with torch.no_grad():
            out = rms(g["x"])
        torch.testing.assert_close(out, g["expected_output"])

    def test_attention_golden(self):
        g = self._load_golden("attention_golden.pt")
        attn = CausalSelfAttention(32, 4, 2, 64, causal=False)
        attn.load_state_dict(g["state_dict"])
        with torch.no_grad():
            out = attn(g["x"])
        torch.testing.assert_close(out, g["expected_output"])

    def test_cross_attention_golden(self):
        g = self._load_golden("cross_attention_golden.pt")
        ca = CrossAttention(32, 4, 2, 64)
        ca.load_state_dict(g["state_dict"])
        with torch.no_grad():
            out = ca(g["x_dec"], g["x_enc"])
        torch.testing.assert_close(out, g["expected_output"])

    def test_ffn_golden(self):
        g = self._load_golden("ffn_golden.pt")
        ffn = SwiGLUFFN(32, 64)
        ffn.load_state_dict(g["state_dict"])
        with torch.no_grad():
            out = ffn(g["x"])
        torch.testing.assert_close(out, g["expected_output"])

    def test_encoder_golden(self):
        g = self._load_golden("encoder_golden.pt")
        config = ModelConfig(vocab_size=100, d_model=32, num_heads=4, num_kv_heads=2,
                             d_ff=64, num_encoder_layers=2, num_decoder_layers=2,
                             max_seq_len=64)
        enc = Encoder(config.vocab_size, config.d_model, config.num_heads,
                      config.num_kv_heads, config.d_ff, config.num_encoder_layers,
                      config.max_seq_len)
        enc.load_state_dict(g["state_dict"])
        with torch.no_grad():
            out = enc(g["input_ids"])
        torch.testing.assert_close(out, g["expected_output"])

    def test_decoder_golden(self):
        g = self._load_golden("decoder_golden.pt")
        config = ModelConfig(vocab_size=100, d_model=32, num_heads=4, num_kv_heads=2,
                             d_ff=64, num_encoder_layers=2, num_decoder_layers=2,
                             max_seq_len=64)
        dec = Decoder(config.vocab_size, config.d_model, config.num_heads,
                      config.num_kv_heads, config.d_ff, config.num_decoder_layers,
                      config.max_seq_len)
        dec.load_state_dict(g["state_dict"])
        with torch.no_grad():
            out = dec(g["input_ids"], g["encoder_output"])
        torch.testing.assert_close(out, g["expected_output"])

    def test_model_golden_forward(self):
        g = self._load_golden("model_golden.pt")
        config = ModelConfig(vocab_size=100, d_model=32, num_heads=4, num_kv_heads=2,
                             d_ff=64, num_encoder_layers=2, num_decoder_layers=2,
                             max_seq_len=64)
        model = EncoderDecoderModel(config)
        model.load_state_dict(g["state_dict"])
        with torch.no_grad():
            logits = model(g["encoder_input_ids"], g["decoder_input_ids"])
        torch.testing.assert_close(logits, g["expected_logits"])

    def test_model_golden_generate(self):
        g = self._load_golden("model_golden.pt")
        config = ModelConfig(vocab_size=100, d_model=32, num_heads=4, num_kv_heads=2,
                             d_ff=64, num_encoder_layers=2, num_decoder_layers=2,
                             max_seq_len=64)
        model = EncoderDecoderModel(config)
        model.load_state_dict(g["state_dict"])
        gen = model.generate(
            g["encoder_input_ids"], g["decoder_input_ids"][:, :2],
            max_new_tokens=4, temperature=0)
        torch.testing.assert_close(gen, g["expected_generate"])

    def test_model_gpu_golden(self):
        g = self._load_golden("model_gpu_golden.pt")
        config = ModelConfig(vocab_size=100, d_model=32, num_heads=4, num_kv_heads=2,
                             d_ff=64, num_encoder_layers=2, num_decoder_layers=2,
                             max_seq_len=64)
        model = EncoderDecoderModelGPU(config)
        model.load_state_dict(g["state_dict"])
        with torch.no_grad():
            logits = model(g["encoder_input_ids"], g["decoder_input_ids"])
            gen = model.generate(
                g["encoder_input_ids"], g["decoder_input_ids"][:, :2],
                max_new_tokens=4, temperature=0)
        torch.testing.assert_close(logits, g["expected_logits"])
        torch.testing.assert_close(gen, g["expected_generate"])
