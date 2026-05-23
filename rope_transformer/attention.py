"""Grouped Query Attention (GQA) with RoPE.

Supports both causal (decoder self-attention) and non-causal (encoder self-attention) modes.
num_kv_heads < num_heads enables GQA; equal values give standard MHA.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import RopeEmbedding


class SelfAttention(nn.Module):
    """Multi-head / Grouped Query self-attention with RoPE.

    Args:
        d_model: model dimension
        num_heads: number of query heads
        num_kv_heads: number of key/value heads (GQA when < num_heads)
        max_seq_len: maximum sequence length for RoPE cache
        rope_theta: RoPE frequency base
        causal: whether to apply causal masking
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        max_seq_len: int,
        rope_theta: float = 10000.0,
        causal: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.num_kv_groups = num_heads // num_kv_heads
        self.causal = causal

        # Q, K, V projections (no bias)
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, d_model, bias=False)

        # RoPE (applied to Q and K, NOT V)
        self.rope = RopeEmbedding(self.head_dim, max_seq_len, rope_theta)

    def forward(self, x: torch.Tensor, positions: torch.Tensor = None) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, seq_len, d_model)
            positions: optional (seq_len,) position indices for RoPE

        Returns:
            output (batch, seq_len, d_model)
        """
        batch, seq_len, _ = x.shape

        q = self.q_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(batch, seq_len, self.num_kv_heads, self.head_dim)

        # Apply RoPE to Q and K
        q = self.rope(q, positions=positions)
        k = self.rope(k, positions=positions)

        # Expand K/V heads to match Q heads (GQA)
        if self.num_kv_groups > 1:
            k = k.unsqueeze(3).expand(-1, -1, -1, self.num_kv_groups, -1)
            k = k.reshape(batch, seq_len, self.num_heads, self.head_dim)
            v = v.unsqueeze(3).expand(-1, -1, -1, self.num_kv_groups, -1)
            v = v.reshape(batch, seq_len, self.num_heads, self.head_dim)

        # (B, H, S, D) format for SDPA
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        output = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=self.causal,
            scale=1.0 / math.sqrt(self.head_dim),
        )

        output = output.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        output = self.o_proj(output)
        return output
