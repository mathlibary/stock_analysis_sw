"""Numerical stability tests for all modules."""

import torch
import pytest

from rope_transformer.rope import precompute_freqs_cis, apply_rope
from rope_transformer.rms_norm import RMSNorm
from rope_transformer.attention import SelfAttention
from rope_transformer.ffn import SwiGLUFFN
from rope_transformer.model import EncoderDecoderModel
from rope_transformer.config import ModelConfig


class TestRopeStability:
    def test_rope_large_magnitude_input(self):
        """RoPE with large values should not produce NaN."""
        cos, sin = precompute_freqs_cis(8, 64)
        x = torch.full((1, 4, 2, 8), 1e6)
        out = apply_rope(x, cos, sin)
        assert not torch.isnan(out).any()

    def test_rope_tiny_magnitude_input(self):
        """RoPE with tiny values should not underflow to zero."""
        cos, sin = precompute_freqs_cis(8, 64)
        x = torch.full((1, 4, 2, 8), 1e-8)
        out = apply_rope(x, cos, sin)
        assert (out.abs() > 0).any()


class TestAttentionStability:
    def test_attention_softmax_numerical_stability(self):
        """Large QK^T values should not cause NaN in softmax."""
        attn = SelfAttention(32, 4, 2, 64, causal=False)
        # Use large weights to get large QK^T values
        attn.q_proj.weight.data.fill_(10.0)
        attn.k_proj.weight.data.fill_(10.0)
        x = torch.randn(1, 4, 32)
        out = attn(x)
        assert not torch.isnan(out).any()

    def test_causal_attention_long_sequence(self):
        """Long sequence causal attention should not NaN."""
        attn = SelfAttention(16, 2, 1, 256, causal=True)
        x = torch.randn(1, 64, 16)
        out = attn(x)
        assert not torch.isnan(out).any()


class TestRMSNormStability:
    def test_rms_norm_near_zero_variance(self):
        """Near-zero variance should be handled by eps."""
        norm = RMSNorm(8)
        x = torch.full((1, 4, 8), 1e-20)
        out = norm(x)
        assert not torch.isnan(out).any()


class TestFFNStability:
    def test_swiglu_large_negative_gate(self):
        """SiLU(-100) should be close to 0, not NaN."""
        ffn = SwiGLUFFN(8, 16)
        ffn.gate_proj.weight.data.fill_(-10.0)
        x = torch.ones(1, 4, 8)
        out = ffn(x)
        assert not torch.isnan(out).any()

    def test_swiglu_large_positive_gate(self):
        """SiLU(100) should not overflow."""
        ffn = SwiGLUFFN(8, 16)
        ffn.gate_proj.weight.data.fill_(10.0)
        x = torch.ones(1, 4, 8)
        out = ffn(x)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()


class TestModelStability:
    def test_deep_model_gradient_flow(self):
        """12-layer encoder + 12-layer decoder: gradient should reach layer 1."""
        config = ModelConfig(vocab_size=100, d_model=32, num_heads=4, num_kv_heads=2,
                             d_ff=64, num_encoder_layers=12, num_decoder_layers=12,
                             max_seq_len=32)
        torch.manual_seed(42)
        model = EncoderDecoderModel(config)
        enc = torch.randint(0, 100, (1, 8))
        dec = torch.randint(0, 100, (1, 8))
        _, loss = model(enc, dec, labels=dec)
        loss.backward()
        # Check first encoder layer has non-zero gradient
        first_layer_grad = model.encoder.layers[0].self_attn.q_proj.weight.grad
        assert first_layer_grad is not None
        assert first_layer_grad.abs().max() > 0

    def test_deep_model_gradient_norm_bounded(self):
        """Gradient norm should not explode."""
        config = ModelConfig(vocab_size=100, d_model=32, num_heads=4, num_kv_heads=2,
                             d_ff=64, num_encoder_layers=12, num_decoder_layers=12,
                             max_seq_len=32)
        torch.manual_seed(42)
        model = EncoderDecoderModel(config)
        enc = torch.randint(0, 100, (1, 8))
        dec = torch.randint(0, 100, (1, 8))
        _, loss = model(enc, dec, labels=dec)
        loss.backward()
        total_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
        assert total_norm < 1000, f"Gradient norm too large: {total_norm}"

    def test_weight_initialization_range(self, small_config):
        """Default PyTorch init should produce weights in reasonable range."""
        torch.manual_seed(42)
        model = EncoderDecoderModel(small_config)
        for name, p in model.named_parameters():
            if "weight" in name and p.dim() >= 2 and "embed" not in name:
                assert p.abs().max() < 1.0, f"{name} weight too large: {p.abs().max()}"

    def test_loss_decreases_over_steps(self):
        """Loss should decrease over 3 training steps."""
        config = ModelConfig(vocab_size=100, d_model=32, num_heads=4, num_kv_heads=2,
                             d_ff=64, num_encoder_layers=2, num_decoder_layers=2,
                             max_seq_len=32)
        torch.manual_seed(42)
        model = EncoderDecoderModel(config)
        enc = torch.randint(0, 100, (2, 8))
        dec = torch.randint(0, 100, (2, 8))
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        losses = []
        for _ in range(3):
            opt.zero_grad()
            _, loss = model(enc, dec, labels=dec)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert losses[0] > losses[-1], f"Loss did not decrease: {losses}"

    def test_gradient_not_zero_at_init(self, small_config):
        """All parameters should have non-zero gradient at initialization."""
        torch.manual_seed(42)
        model = EncoderDecoderModel(small_config)
        enc = torch.randint(0, small_config.vocab_size, (2, 4))
        dec = torch.randint(0, small_config.vocab_size, (2, 4))
        _, loss = model(enc, dec, labels=dec)
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and p.grad.abs().max() > 0, f"{name} has zero grad"

    def test_float64_precision(self):
        """Float64 should give similar results to float32."""
        config = ModelConfig(vocab_size=100, d_model=32, num_heads=4, num_kv_heads=2,
                             d_ff=64, num_encoder_layers=1, num_decoder_layers=1,
                             max_seq_len=16)
        torch.manual_seed(42)
        model32 = EncoderDecoderModel(config)
        torch.manual_seed(42)
        model64 = EncoderDecoderModel(config).to(torch.float64)
        enc = torch.randint(0, 100, (1, 4))
        dec = torch.randint(0, 100, (1, 4))
        with torch.no_grad():
            out32 = model32(enc, dec)
            out64 = model64(enc, dec)
        rel_error = (out32.float() - out64.float()).abs().max() / out64.float().abs().max()
        assert rel_error < 0.1, f"Float32 vs Float64 mismatch: {rel_error}"

    def test_rope_different_rope_thetas(self):
        """Different rope_theta values should work."""
        cos1, sin1 = precompute_freqs_cis(8, 64, rope_theta=10000.0)
        cos2, sin2 = precompute_freqs_cis(8, 64, rope_theta=500000.0)
        x = torch.randn(1, 4, 1, 8)
        out1 = apply_rope(x, cos1, sin1)
        out2 = apply_rope(x, cos2, sin2)
        assert not torch.allclose(out1, out2)  # different rotations

    def test_ffn_bfloat16_upcast(self):
        """FFN with bfloat16 should upcast and work without overflow."""
        ffn = SwiGLUFFN(16, 32)
        x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
        out = ffn(x)
        assert out.dtype == torch.bfloat16
        assert not torch.isnan(out).any()

    def test_rms_norm_gradient_stability(self):
        """RMSNorm gradient should be stable for extreme inputs."""
        norm = RMSNorm(8)
        x = torch.randn(1, 2, 8) * 10.0
        x.requires_grad_(True)
        out = norm(x)
        out.sum().backward()
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()
