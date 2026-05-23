"""Unit tests for RMSNorm."""

import torch
import torch.nn as nn
import pytest

from rope_transformer.rms_norm import RMSNorm


class TestRMSNormUnit:

    def test_rms_norm_output_shape(self):
        norm = RMSNorm(8)
        x = torch.randn(2, 4, 8)
        out = norm(x)
        assert out.shape == x.shape

    def test_rms_norm_zero_input(self):
        """Zero input should not produce NaN (eps protection)."""
        norm = RMSNorm(8)
        x = torch.zeros(2, 4, 8)
        out = norm(x)
        assert not torch.isnan(out).any()
        assert torch.allclose(out, torch.zeros_like(out))

    def test_rms_norm_unit_variance(self):
        """Random input should be normalized to unit variance along dim=-1."""
        norm = RMSNorm(64)
        x = torch.randn(2, 16, 64)
        out = norm(x)
        var = out.float().var(dim=-1, unbiased=False)
        assert torch.allclose(var, torch.ones_like(var), atol=0.1)

    def test_rms_norm_weight_scaling(self):
        """Weight of 2.0 should double the output."""
        norm2 = RMSNorm(8)
        norm2.weight.data.fill_(2.0)
        norm1 = RMSNorm(8)
        norm1.weight.data.fill_(1.0)
        x = torch.randn(2, 4, 8)
        out2 = norm2(x)
        out1 = norm1(x)
        torch.testing.assert_close(out2, 2.0 * out1)

    def test_rms_norm_vs_layer_norm(self):
        """RMSNorm does NOT subtract mean, unlike LayerNorm."""
        x = torch.randn(2, 4, 8)
        ln = nn.LayerNorm(8, elementwise_affine=False, eps=1e-6)
        rms = RMSNorm(8, eps=1e-6)
        rms.weight.data.fill_(1.0)
        out_ln = ln(x)
        out_rms = rms(x)
        # They should differ because RMSNorm doesn't subtract mean
        assert not torch.allclose(out_ln, out_rms)

    def test_rms_norm_batch_independence(self):
        """Each batch item should be normalized independently."""
        norm = RMSNorm(8)
        norm.weight.data.fill_(1.0)
        x1 = torch.randn(1, 4, 8)
        x2 = torch.randn(1, 4, 8)
        out_individual = torch.cat([norm(x1), norm(x2)], dim=0)
        out_batched = norm(torch.cat([x1, x2], dim=0))
        torch.testing.assert_close(out_individual, out_batched)

    def test_rms_norm_identical_input(self):
        """All equal values should normalize to ±weight/sqrt(1+eps)."""
        norm = RMSNorm(8)
        norm.weight.data.fill_(1.0)
        x = torch.full((2, 4, 8), 3.0)
        out = norm(x)
        expected = 3.0 / torch.sqrt(torch.tensor(9.0 + 1e-6))
        torch.testing.assert_close(out, torch.full_like(out, expected))

    def test_rms_norm_2d_input(self):
        """2D input (S, D) should work."""
        norm = RMSNorm(8)
        x = torch.randn(4, 8)
        out = norm(x)
        assert out.shape == x.shape

    def test_rms_norm_train_eval_consistent(self):
        """RMSNorm should give same output in train and eval mode."""
        norm = RMSNorm(8)
        x = torch.randn(2, 4, 8)
        norm.train()
        out_train = norm(x)
        norm.eval()
        out_eval = norm(x)
        torch.testing.assert_close(out_train, out_eval)
