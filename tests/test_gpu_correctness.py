"""GPU correctness: Verify GPU version produces same results as CPU version."""

import torch
import pytest

from rope_transformer.config import ModelConfig


class TestGPUCorectness:
    """Verify GPU module outputs match CPU module outputs."""

    def test_rope_gpu_vs_cpu(self):
        from rope_transformer.rope import RopeEmbedding
        from rope_transformer_gpu.rope_gpu import RopeEmbeddingGPU

        torch.manual_seed(42)
        rope_cpu = RopeEmbedding(8, 64)
        torch.manual_seed(42)
        rope_gpu = RopeEmbeddingGPU(8, 64)
        x = torch.randn(2, 4, 1, 8)
        with torch.no_grad():
            out_cpu = rope_cpu(x)
            out_gpu = rope_gpu(x)
        torch.testing.assert_close(out_cpu, out_gpu)

    def test_attention_gpu_vs_cpu(self, default_config):
        from rope_transformer.attention import CausalSelfAttention
        from rope_transformer_gpu.attention_gpu import CausalSelfAttentionGPU

        torch.manual_seed(42)
        attn_cpu = CausalSelfAttention(
            default_config.d_model, default_config.num_heads,
            default_config.num_kv_heads, default_config.max_seq_len, causal=False)
        torch.manual_seed(42)
        attn_gpu = CausalSelfAttentionGPU(
            default_config.d_model, default_config.num_heads,
            default_config.num_kv_heads, default_config.max_seq_len, causal=False)
        x = torch.randn(1, 4, default_config.d_model)
        with torch.no_grad():
            out_cpu = attn_cpu(x)
            out_gpu = attn_gpu(x)
        torch.testing.assert_close(out_cpu, out_gpu, atol=1e-5, rtol=1e-4)

    def test_cross_attention_gpu_vs_cpu(self, default_config):
        from rope_transformer.cross_attention import CrossAttention
        from rope_transformer_gpu.cross_attention_gpu import CrossAttentionGPU

        torch.manual_seed(42)
        ca_cpu = CrossAttention(
            default_config.d_model, default_config.num_heads,
            default_config.num_kv_heads, default_config.max_seq_len)
        torch.manual_seed(42)
        ca_gpu = CrossAttentionGPU(
            default_config.d_model, default_config.num_heads,
            default_config.num_kv_heads, default_config.max_seq_len)
        x_dec = torch.randn(1, 4, default_config.d_model)
        x_enc = torch.randn(1, 6, default_config.d_model)
        with torch.no_grad():
            out_cpu = ca_cpu(x_dec, x_enc)
            out_gpu = ca_gpu(x_dec, x_enc)
        torch.testing.assert_close(out_cpu, out_gpu, atol=1e-5, rtol=1e-4)

    def test_ffn_gpu_vs_cpu(self, default_config):
        from rope_transformer.ffn import SwiGLUFFN
        from rope_transformer_gpu.ffn_gpu import SwiGLUFFNGPU

        torch.manual_seed(42)
        ffn_cpu = SwiGLUFFN(default_config.d_model, default_config.d_ff)
        torch.manual_seed(42)
        ffn_gpu = SwiGLUFFNGPU(default_config.d_model, default_config.d_ff)
        x = torch.randn(1, 4, default_config.d_model)
        with torch.no_grad():
            out_cpu = ffn_cpu(x)
            out_gpu = ffn_gpu(x)
        torch.testing.assert_close(out_cpu, out_gpu)

    def test_encoder_gpu_vs_cpu(self, default_config):
        from rope_transformer.encoder import Encoder
        from rope_transformer_gpu.encoder_gpu import EncoderGPU

        torch.manual_seed(42)
        enc_cpu = Encoder(
            default_config.vocab_size, default_config.d_model,
            default_config.num_heads, default_config.num_kv_heads,
            default_config.d_ff, default_config.num_encoder_layers,
            default_config.max_seq_len)
        torch.manual_seed(42)
        enc_gpu = EncoderGPU(
            default_config.vocab_size, default_config.d_model,
            default_config.num_heads, default_config.num_kv_heads,
            default_config.d_ff, default_config.num_encoder_layers,
            default_config.max_seq_len)
        x = torch.randint(0, default_config.vocab_size, (1, 4))
        with torch.no_grad():
            out_cpu = enc_cpu(x)
            out_gpu = enc_gpu(x)
        torch.testing.assert_close(out_cpu, out_gpu, atol=1e-5, rtol=1e-4)

    def test_decoder_gpu_vs_cpu(self, default_config):
        from rope_transformer.decoder import Decoder
        from rope_transformer_gpu.decoder_gpu import DecoderGPU

        torch.manual_seed(42)
        dec_cpu = Decoder(
            default_config.vocab_size, default_config.d_model,
            default_config.num_heads, default_config.num_kv_heads,
            default_config.d_ff, default_config.num_decoder_layers,
            default_config.max_seq_len)
        torch.manual_seed(42)
        dec_gpu = DecoderGPU(
            default_config.vocab_size, default_config.d_model,
            default_config.num_heads, default_config.num_kv_heads,
            default_config.d_ff, default_config.num_decoder_layers,
            default_config.max_seq_len)
        ids = torch.randint(0, default_config.vocab_size, (1, 4))
        enc_out = torch.randn(1, 6, default_config.d_model)
        with torch.no_grad():
            out_cpu = dec_cpu(ids, enc_out)
            out_gpu = dec_gpu(ids, enc_out)
        torch.testing.assert_close(out_cpu, out_gpu, atol=1e-5, rtol=1e-4)

    def test_model_gpu_vs_cpu_forward(self, small_config):
        from rope_transformer.model import EncoderDecoderModel
        from rope_transformer_gpu.model_gpu import EncoderDecoderModelGPU

        torch.manual_seed(42)
        model_cpu = EncoderDecoderModel(small_config)
        torch.manual_seed(42)
        model_gpu = EncoderDecoderModelGPU(small_config)
        enc = torch.randint(0, small_config.vocab_size, (1, 4))
        dec = torch.randint(0, small_config.vocab_size, (1, 4))
        with torch.no_grad():
            out_cpu = model_cpu(enc, dec)
            out_gpu = model_gpu(enc, dec)
        torch.testing.assert_close(out_cpu, out_gpu, atol=1e-5, rtol=1e-4)

    def test_model_gpu_vs_cpu_generate(self, small_config):
        from rope_transformer.model import EncoderDecoderModel
        from rope_transformer_gpu.model_gpu import EncoderDecoderModelGPU

        torch.manual_seed(42)
        model_cpu = EncoderDecoderModel(small_config)
        torch.manual_seed(42)
        model_gpu = EncoderDecoderModelGPU(small_config)
        enc = torch.randint(0, small_config.vocab_size, (1, 4))
        dec = torch.randint(0, small_config.vocab_size, (1, 2))
        gen_cpu = model_cpu.generate(enc, dec, max_new_tokens=4, temperature=0)
        gen_gpu = model_gpu.generate(enc, dec, max_new_tokens=4, temperature=0)
        torch.testing.assert_close(gen_cpu, gen_gpu)

    def test_gpu_version_gradient_flow(self, small_config):
        from rope_transformer_gpu.model_gpu import EncoderDecoderModelGPU

        torch.manual_seed(42)
        model = EncoderDecoderModelGPU(small_config)
        enc = torch.randint(0, small_config.vocab_size, (1, 4))
        dec = torch.randint(0, small_config.vocab_size, (1, 4))
        _, loss = model(enc, dec, labels=dec)
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and p.grad.abs().max() > 0, f"{name} has no/zero grad"

    def test_gpu_version_kv_cache_equiv(self, small_config):
        from rope_transformer_gpu.model_gpu import EncoderDecoderModelGPU

        torch.manual_seed(42)
        model = EncoderDecoderModelGPU(small_config)
        enc = torch.randint(0, small_config.vocab_size, (1, 4))
        dec = torch.randint(0, small_config.vocab_size, (1, 4))
        with torch.no_grad():
            full = model(enc, dec)
            prefix = model(enc, dec[:, :3])
        torch.testing.assert_close(full[:, :3], prefix[:, :3])
