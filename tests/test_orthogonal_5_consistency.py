"""Orthogonal method 5: Internal consistency tests.

These tests verify that different code paths produce mutually consistent results.
Each test checks a self-consistency property that must hold if the code is correct,
independent of specific weight values.
"""

import torch
import pytest

from rope_transformer.rope import RopeEmbedding, precompute_freqs_cis, apply_rope
from rope_transformer.rms_norm import RMSNorm
from rope_transformer.attention import SelfAttention
from rope_transformer.cross_attention import CrossAttention
from rope_transformer.ffn import SwiGLUFFN
from rope_transformer.encoder import EncoderBlock, Encoder
from rope_transformer.decoder import DecoderBlock
from rope_transformer.config import ModelConfig
from rope_transformer.model import EncoderDecoderModel


# ── RMSNorm Scale Invariance ──────────────────────────────────────────────

class TestRMSNormScaleInvariance:
    """RMSNorm normalizes by RMS, so scaling input by c > 0 should not change output."""

    def test_rms_norm_scale_invariance_large(self):
        """RMSNorm(c * x) ≈ RMSNorm(x) for c > 0 (eps effect negligible for large RMS)."""
        norm = RMSNorm(64)
        norm.weight.data.fill_(1.0)
        x = torch.randn(2, 8, 64)
        ref = norm(x)
        for scale in [2.0, 10.0, 100.0]:
            scaled = norm(x * scale)
            torch.testing.assert_close(scaled, ref)

    def test_rms_norm_scale_invariance_small_eps(self):
        """RMSNorm(c * x) ≈ RMSNorm(x) for c > 0, with negligible eps."""
        norm = RMSNorm(64, eps=1e-12)
        norm.weight.data.fill_(1.0)
        x = torch.randn(2, 8, 64)
        ref = norm(x)
        for scale in [0.1, 2.0, 100.0]:
            scaled = norm(x * scale)
            torch.testing.assert_close(scaled, ref)

    def test_rms_norm_sign_preserving(self):
        """RMSNorm(-x) = -RMSNorm(x): RMS is sign-invariant but x carries sign."""
        norm = RMSNorm(64)
        norm.weight.data.fill_(1.0)
        x = torch.randn(2, 8, 64)
        pos = norm(x)
        neg = norm(-x)
        torch.testing.assert_close(neg, -pos)

    def test_rms_norm_batch_scale_independence(self):
        """Scaling one sample in a batch should not affect the other."""
        norm = RMSNorm(8)
        norm.weight.data.fill_(1.0)
        x = torch.randn(2, 4, 8)
        out_ref = norm(x)
        x_mod = x.clone()
        x_mod[0] = x_mod[0] * 5.0
        out_mod = norm(x_mod)
        # Sample 1 (index 1) should be unchanged
        torch.testing.assert_close(out_ref[1], out_mod[1], atol=1e-5, rtol=1e-5)


# ── Residual Passthrough ──────────────────────────────────────────────────

class TestResidualPassthrough:
    """When sublayer outputs are zero, residual connections pass input through unchanged."""

    def test_encoder_block_residual_passthrough(self):
        """Zero all weights → self_attn and ffn output zero → block output = input."""
        block = EncoderBlock(d_model=16, num_heads=2, num_kv_heads=1,
                             d_ff=32, max_seq_len=32)
        for p in block.parameters():
            p.data.zero_()
        x = torch.randn(2, 4, 16)
        out = block(x)
        torch.testing.assert_close(out, x)

    def test_decoder_block_residual_passthrough(self):
        """Zero all weights → all sublayers output zero → block output = input."""
        block = DecoderBlock(d_model=16, num_heads=2, num_kv_heads=1,
                             d_ff=32, max_seq_len=32)
        for p in block.parameters():
            p.data.zero_()
        x = torch.randn(2, 4, 16)
        enc_out = torch.randn(2, 6, 16)
        out = block(x, enc_out)
        torch.testing.assert_close(out, x)

    def test_encoder_block_attention_zero_residual(self):
        """When only attention weights are zero, ffn still transforms → output != input."""
        block = EncoderBlock(d_model=16, num_heads=2, num_kv_heads=1,
                             d_ff=32, max_seq_len=32)
        # Zero attention weights only
        for name, p in block.self_attn.named_parameters():
            p.data.zero_()
        x = torch.randn(2, 4, 16)
        out = block(x)
        # FFN still active → output should differ from input
        assert not torch.allclose(out, x)

    def test_encoder_block_ffn_zero_residual(self):
        """When only FFN weights are zero, attention still transforms."""
        block = EncoderBlock(d_model=16, num_heads=2, num_kv_heads=1,
                             d_ff=32, max_seq_len=32)
        for name, p in block.ffn.named_parameters():
            p.data.zero_()
        x = torch.randn(2, 4, 16)
        out = block(x)
        assert not torch.allclose(out, x)


# ── Cross-Attention / Self-Attention Equivalence ──────────────────────────

class TestCrossSelfAttentionEquivalence:
    """Cross-attention with same Q/K source and matching weights = non-causal self-attention."""

    def test_cross_attn_equals_self_attn_same_source(self):
        """When decoder_input == encoder_output and weights match, cross = self (non-causal)."""
        d_model = 32
        num_heads = 4
        num_kv_heads = 2
        max_seq_len = 64

        torch.manual_seed(42)
        self_attn = SelfAttention(d_model, num_heads, num_kv_heads,
                                  max_seq_len, causal=False)

        torch.manual_seed(42)
        cross_attn = CrossAttention(d_model, num_heads, num_kv_heads, max_seq_len)

        # Verify weights are identical (same seed)
        for (n_s, p_s), (n_c, p_c) in zip(self_attn.named_parameters(),
                                           cross_attn.named_parameters()):
            assert torch.equal(p_s, p_c), f"Weight mismatch: {n_s} vs {n_c}"

        x = torch.randn(2, 6, d_model)
        with torch.no_grad():
            out_self = self_attn(x)
            out_cross = cross_attn(x, x)

        torch.testing.assert_close(out_self, out_cross)

    def test_cross_attn_differs_from_self_attn_different_kv_source(self):
        """Cross-attention with different K/V source should differ from self-attention."""
        d_model = 32
        num_heads = 4
        num_kv_heads = 2
        max_seq_len = 64

        torch.manual_seed(42)
        self_attn = SelfAttention(d_model, num_heads, num_kv_heads,
                                  max_seq_len, causal=False)
        torch.manual_seed(42)
        cross_attn = CrossAttention(d_model, num_heads, num_kv_heads, max_seq_len)

        x_dec = torch.randn(2, 4, d_model)
        x_enc = torch.randn(2, 6, d_model)

        with torch.no_grad():
            out_self = self_attn(x_dec)
            out_cross = cross_attn(x_dec, x_enc)

        assert not torch.allclose(out_self, out_cross)

    def test_cross_attn_mha_equals_self_attn_mha(self, mha_config):
        """Same test in MHA mode (num_kv_heads == num_heads)."""
        d_model = mha_config.d_model
        num_heads = mha_config.num_heads
        max_seq_len = mha_config.max_seq_len

        torch.manual_seed(42)
        self_attn = SelfAttention(d_model, num_heads, num_heads,
                                  max_seq_len, causal=False)
        torch.manual_seed(42)
        cross_attn = CrossAttention(d_model, num_heads, num_heads, max_seq_len)

        x = torch.randn(2, 6, d_model)
        with torch.no_grad():
            out_self = self_attn(x)
            out_cross = cross_attn(x, x)

        torch.testing.assert_close(out_self, out_cross)


# ── Generate / Forward Consistency ────────────────────────────────────────

class TestGenerateForwardConsistency:
    """generate() with temperature=0 must produce tokens matching argmax of forward logits."""

    def test_generate_greedy_matches_forward_argmax(self, small_config):
        """Each step of greedy generate must match argmax of full forward logit.

        logits[0, t, :] predicts the token at position t+1, so:
        argmax(logits[0, t, :]) should equal gen[0, t+1] for all generated tokens.
        """
        torch.manual_seed(42)
        model = EncoderDecoderModel(small_config)
        model.eval()

        enc = torch.randint(0, small_config.vocab_size, (1, 4))
        dec_prefix = torch.randint(0, small_config.vocab_size, (1, 2))

        # Generate 4 tokens greedily
        gen = model.generate(enc, dec_prefix, max_new_tokens=4, temperature=0)

        # Run forward on the full generated sequence
        with torch.no_grad():
            logits = model(enc, gen)

        # logits[0, t, :].argmax() predicts token at position t+1
        prefix_len = dec_prefix.shape[1]
        for step in range(4):
            logit_pos = prefix_len - 1 + step  # position that predicted the next token
            gen_pos = prefix_len + step          # the generated token position
            predicted_token = logits[0, logit_pos, :].argmax().item()
            assert predicted_token == gen[0, gen_pos].item(), (
                f"Step {step}: logits at pos {logit_pos} predicted {predicted_token}, "
                f"but generate produced {gen[0, gen_pos].item()} at pos {gen_pos}"
            )

    def test_generate_multistep_prefix_consistency(self, small_config):
        """After generating N tokens, a fresh forward should produce consistent logits."""
        torch.manual_seed(42)
        model = EncoderDecoderModel(small_config)
        model.eval()

        enc = torch.randint(0, small_config.vocab_size, (1, 4))
        dec_prefix = torch.randint(0, small_config.vocab_size, (1, 2))

        # Generate
        gen = model.generate(enc, dec_prefix, max_new_tokens=3, temperature=0)

        with torch.no_grad():
            logits_full = model(enc, gen)

        # The prefix part should still match a separate forward of just the prefix
        with torch.no_grad():
            logits_prefix = model(enc, gen[:, :2])

        torch.testing.assert_close(logits_full[:, :2], logits_prefix[:, :2])

    def test_forward_kv_prefix_property(self, small_config):
        """First t tokens of full forward == forward of just first t tokens."""
        torch.manual_seed(42)
        model = EncoderDecoderModel(small_config)
        model.eval()

        enc = torch.randint(0, small_config.vocab_size, (1, 4))
        dec_full = torch.randint(0, small_config.vocab_size, (1, 6))

        with torch.no_grad():
            logits_full = model(enc, dec_full)
            for t in range(1, 7):
                logits_prefix = model(enc, dec_full[:, :t])
                torch.testing.assert_close(logits_full[:, :t], logits_prefix[:, :t])

    def test_generate_batch_two_samples_consistency(self, small_config):
        """Each sample in a batch should produce same result as if run alone."""
        torch.manual_seed(42)
        model = EncoderDecoderModel(small_config)
        model.eval()

        enc = torch.randint(0, small_config.vocab_size, (2, 4))
        dec = torch.randint(0, small_config.vocab_size, (2, 2))

        gen_batch = model.generate(enc, dec, max_new_tokens=4, temperature=0)
        gen_0 = model.generate(enc[:1], dec[:1], max_new_tokens=4, temperature=0)
        gen_1 = model.generate(enc[1:], dec[1:], max_new_tokens=4, temperature=0)

        torch.testing.assert_close(gen_batch[0:1], gen_0)
        torch.testing.assert_close(gen_batch[1:2], gen_1)


# ── Attention Permutation Equivariance (without RoPE) ─────────────────────

class TestAttentionPermutationEquivariance:
    """Bidirectional attention without position encoding is permutation-equivariant."""

    def test_self_attention_permutation_equivariance(self):
        """Permuting input tokens → output tokens permuted identically (RoPE disabled)."""
        d_model = 16
        attn = SelfAttention(d_model, 2, 1, 64, causal=False)

        # Disable RoPE: at position 0, cos=1, sin=0 everywhere → identity
        original_forward = attn.rope.forward
        attn.rope.forward = lambda x, positions=None: x

        x = torch.randn(1, 5, d_model)
        perm = torch.tensor([3, 0, 4, 1, 2])

        with torch.no_grad():
            out_orig = attn(x)
            out_perm = attn(x[:, perm, :])

        # Restore
        attn.rope.forward = original_forward

        # Output at permuted positions should equal permuted original output
        torch.testing.assert_close(out_perm[:, :, :], out_orig[:, perm, :])

    def test_encoder_permutation_equivariance_without_rope(self):
        """Encoder without RoPE should be permutation-equivariant."""
        enc = Encoder(vocab_size=100, d_model=16, num_heads=2, num_kv_heads=1,
                      d_ff=32, num_layers=2, max_seq_len=32)

        # Disable RoPE in all attention layers
        for layer in enc.layers:
            layer.self_attn.rope.forward = lambda x, positions=None: x

        token_ids = torch.randint(0, 100, (1, 5))
        perm = torch.tensor([2, 0, 4, 1, 3])

        with torch.no_grad():
            out_orig = enc(token_ids)
            out_perm = enc(token_ids[:, perm])

        torch.testing.assert_close(out_perm, out_orig[:, perm, :], atol=1e-4, rtol=1e-4)


# ── Encoder Identical-Input Output Invariance ─────────────────────────────

class TestEncoderIdenticalInputInvariance:
    """When all input tokens are identical, bidirectional attention produces identical outputs."""

    def test_encoder_identical_tokens_same_output(self):
        """All positions with the same token → all output positions equal (no RoPE)."""
        enc = Encoder(vocab_size=100, d_model=16, num_heads=2, num_kv_heads=1,
                      d_ff=32, num_layers=2, max_seq_len=32)

        # Disable RoPE for all layers
        for layer in enc.layers:
            layer.self_attn.rope.forward = lambda x, positions=None: x

        # All tokens are the same
        token_ids = torch.full((1, 6), 42, dtype=torch.long)

        with torch.no_grad():
            out = enc(token_ids)

        # All 6 output positions should be identical
        for pos in range(1, 6):
            torch.testing.assert_close(out[:, 0, :], out[:, pos, :], atol=1e-5, rtol=1e-5)

    def test_encoder_different_tokens_different_output(self):
        """Different tokens at different positions → different outputs (sanity check)."""
        enc = Encoder(vocab_size=100, d_model=16, num_heads=2, num_kv_heads=1,
                      d_ff=32, num_layers=2, max_seq_len=32)

        # Disable RoPE for all layers
        for layer in enc.layers:
            layer.self_attn.rope.forward = lambda x, positions=None: x

        token_ids = torch.randint(0, 100, (1, 6))

        with torch.no_grad():
            out = enc(token_ids)

        # With different tokens and no RoPE, outputs should generally differ
        all_close = True
        for pos in range(1, 6):
            if not torch.allclose(out[:, 0, :], out[:, pos, :], atol=1e-4):
                all_close = False
                break
        assert not all_close, "Different tokens should produce different outputs"

    def test_encoder_with_rope_differs_from_without_rope(self):
        """With different tokens, RoPE changes encoder output (position sensitivity)."""
        enc_with_rope = Encoder(vocab_size=100, d_model=16, num_heads=2, num_kv_heads=1,
                                d_ff=32, num_layers=2, max_seq_len=32)

        # Create a copy with identical weights but RoPE disabled
        enc_no_rope = Encoder(vocab_size=100, d_model=16, num_heads=2, num_kv_heads=1,
                              d_ff=32, num_layers=2, max_seq_len=32)
        enc_no_rope.load_state_dict(enc_with_rope.state_dict())
        for layer in enc_no_rope.layers:
            layer.self_attn.rope.forward = lambda x, positions=None: x

        token_ids = torch.randint(0, 100, (1, 6))

        with torch.no_grad():
            out_with = enc_with_rope(token_ids)
            out_without = enc_no_rope(token_ids)

        # Outputs should differ because RoPE adds position information
        assert not torch.allclose(out_with, out_without, atol=1e-4)


# ── SwiGLU FFN Properties ─────────────────────────────────────────────────

class TestSwiGLUConsistency:
    """SwiGLU FFN self-consistency properties."""

    def test_swiglu_zero_input_zero_output(self):
        """Zero input → zero output (since gate_proj(0)=0, up_proj(0)=0)."""
        ffn = SwiGLUFFN(16, 32)
        x = torch.zeros(2, 4, 16)
        out = ffn(x)
        torch.testing.assert_close(out, torch.zeros_like(out))

    def test_swiglu_zero_gate_zero_output(self):
        """When gate weights are zero: SiLU(0)=0 → output=0 regardless of up_proj."""
        ffn = SwiGLUFFN(16, 32)
        ffn.gate_proj.weight.data.zero_()
        # up_proj has random weights
        x = torch.randn(2, 4, 16)
        out = ffn(x)
        torch.testing.assert_close(out, torch.zeros_like(out))

    def test_swiglu_zero_up_proj_zero_output(self):
        """When up_proj weights are zero: gate * 0 = 0 → output=0."""
        ffn = SwiGLUFFN(16, 32)
        ffn.up_proj.weight.data.zero_()
        x = torch.randn(2, 4, 16)
        out = ffn(x)
        torch.testing.assert_close(out, torch.zeros_like(out))

    def test_swiglu_linearity_wrt_down_proj(self):
        """SwiGLU is linear in down_proj weights (since gate*up is constant w.r.t. down_proj)."""
        ffn1 = SwiGLUFFN(8, 16)
        ffn2 = SwiGLUFFN(8, 16)
        # Same gate and up, different down
        ffn2.gate_proj.weight.data = ffn1.gate_proj.weight.data.clone()
        ffn2.up_proj.weight.data = ffn1.up_proj.weight.data.clone()
        ffn2.down_proj.weight.data = ffn1.down_proj.weight.data * 2.0

        x = torch.randn(2, 4, 8)
        with torch.no_grad():
            out1 = ffn1(x)
            out2 = ffn2(x)

        torch.testing.assert_close(out2, out1 * 2.0)


# ── RoPE Properties ───────────────────────────────────────────────────────

class TestRopeConsistency:
    """RoPE self-consistency properties."""

    def test_rope_zero_position_zero_rotation(self):
        """At position 0, cos=1, sin=0 → RoPE is identity."""
        head_dim = 8
        cos, sin = precompute_freqs_cis(head_dim, 128)
        x = torch.randn(2, 4, 1, head_dim)
        out = apply_rope(x, cos, sin, positions=torch.tensor([0, 0, 0, 0]))
        torch.testing.assert_close(out, x)

    def test_rope_relative_position_independence(self):
        """Q_i · K_j should depend only on relative position (i-j), not absolute."""
        head_dim = 8
        cos, sin = precompute_freqs_cis(head_dim, 128)
        x = torch.randn(1, 1, 1, head_dim)

        # Q at pos 10, K at pos 15: relative = -5
        q10 = apply_rope(x.clone(), cos, sin, positions=torch.tensor([10]))
        k15 = apply_rope(x.clone(), cos, sin, positions=torch.tensor([15]))
        dot_10_15 = (q10 * k15).sum()

        # Q at pos 20, K at pos 25: relative = -5
        q20 = apply_rope(x.clone(), cos, sin, positions=torch.tensor([20]))
        k25 = apply_rope(x.clone(), cos, sin, positions=torch.tensor([25]))
        dot_20_25 = (q20 * k25).sum()

        torch.testing.assert_close(dot_10_15, dot_20_25, atol=1e-5, rtol=1e-5)

    def test_rope_broadcast_consistency(self):
        """Same tensor reshaped (with different num_heads) should produce equivalent results."""
        head_dim = 8
        cos, sin = precompute_freqs_cis(head_dim, 128)
        x = torch.randn(1, 4, 8)  # (B, S, D) no heads dim

        out_2d = apply_rope(x, cos, sin)

        # Same but with explicit head dim
        x_3d = x.unsqueeze(2)  # (B, S, 1, D)
        out_3d = apply_rope(x_3d, cos, sin)
        out_3d_flat = out_3d.squeeze(2)

        torch.testing.assert_close(out_2d, out_3d_flat)
