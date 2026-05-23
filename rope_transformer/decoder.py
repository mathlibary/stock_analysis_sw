"""Decoder for the modern Transformer.

DecoderBlock: Pre-RMSNorm → Causal Self-Attention (with RoPE) → Residual
              → Pre-RMSNorm → Cross-Attention (to encoder) → Residual
              → Pre-RMSNorm → SwiGLU FFN → Residual

Decoder: Token Embedding → N × DecoderBlock → RMSNorm
"""

import torch
import torch.nn as nn

from .rms_norm import RMSNorm
from .attention import CausalSelfAttention
from .cross_attention import CrossAttention
from .ffn import SwiGLUFFN


class DecoderBlock(nn.Module):
    """Single decoder block with Pre-RMSNorm, causal self-attention,
     cross-attention, and SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        d_ff: int,
        max_seq_len: int,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.self_attn = CausalSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            max_seq_len=max_seq_len,
            rope_theta=rope_theta,
            causal=True,  # Decoder self-attention is causal
        )
        self.cross_attn = CrossAttention(
            d_model=d_model,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            max_seq_len=max_seq_len,
            rope_theta=rope_theta,
        )
        self.ffn = SwiGLUFFN(d_model=d_model, d_ff=d_ff)
        self.self_attn_norm = RMSNorm(d_model, eps=norm_eps)
        self.cross_attn_norm = RMSNorm(d_model, eps=norm_eps)
        self.ffn_norm = RMSNorm(d_model, eps=norm_eps)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, encoder_output: torch.Tensor) -> torch.Tensor:
        # Pre-norm: norm → causal self-attention → residual
        x = x + self.dropout(self.self_attn(self.self_attn_norm(x)))
        # Pre-norm: norm → cross-attention (to encoder) → residual
        x = x + self.dropout(self.cross_attn(self.cross_attn_norm(x), encoder_output))
        # Pre-norm: norm → ffn → residual
        x = x + self.dropout(self.ffn(self.ffn_norm(x)))
        return x


class Decoder(nn.Module):
    """Full decoder stack: Embedding + N blocks + final RMSNorm."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        d_ff: int,
        num_layers: int,
        max_seq_len: int,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            DecoderBlock(
                d_model=d_model,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                d_ff=d_ff,
                max_seq_len=max_seq_len,
                rope_theta=rope_theta,
                norm_eps=norm_eps,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])
        self.norm = RMSNorm(d_model, eps=norm_eps)

    def forward(self, input_ids: torch.Tensor, encoder_output: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, encoder_output)
        x = self.norm(x)
        return x
