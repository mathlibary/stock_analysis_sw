"""Grouped Query Attention (GQA) with RoPE.

Supports both causal (decoder self-attention) and non-causal (encoder self-attention) modes.
num_kv_heads < num_heads enables GQA; equal values give standard MHA.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import RopeEmbedding


class CausalSelfAttention(nn.Module):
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

    def forward(self, x: torch.Tensor, kv_cache: tuple = None) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, seq_len, d_model)
            kv_cache: optional tuple of (k_cache, v_cache) for incremental decoding

        Returns:
            output (batch, seq_len, d_model)
        """
        batch, seq_len, _ = x.shape

        q = self.q_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(batch, seq_len, self.num_kv_heads, self.head_dim)

        # Apply RoPE to Q and K
        positions = None
        if kv_cache is not None:
            cache_len = kv_cache[0].shape[2] if kv_cache[0].dim() == 4 else kv_cache[0].shape[1]
            positions = torch.arange(cache_len, cache_len + seq_len, device=x.device)
        q = self.rope(q, positions=positions)
        k = self.rope(k, positions=positions)

        # Expand K/V heads to match Q heads (GQA)
        if self.num_kv_groups > 1:
            k = k.unsqueeze(3).expand(-1, -1, -1, self.num_kv_groups, -1)
            k = k.reshape(batch, seq_len, self.num_heads, self.head_dim)
            v = v.unsqueeze(3).expand(-1, -1, -1, self.num_kv_groups, -1)
            v = v.reshape(batch, seq_len, self.num_heads, self.head_dim)

        # KV Cache: append to existing cache
        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            k = torch.cat([k_cache, k], dim=2) if k_cache.dim() == 4 else torch.cat([k_cache.unsqueeze(0), k], dim=2)
            v = torch.cat([v_cache, v], dim=2) if v_cache.dim() == 4 else torch.cat([v_cache.unsqueeze(0), v], dim=2)

        # Scaled dot-product attention
        # (B, H, S, D) format for torch's SDPA
        q = q.transpose(1, 2)  # (B, num_heads, seq_len, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Determine is_causal for SDPA
        is_causal = self.causal and kv_cache is None
        attn_mask = None
        if self.causal and not is_causal:
            # When using KV cache, build a causal mask for the full sequence
            full_len = k.shape[2]
            q_len = q.shape[2]
            attn_mask = torch.triu(
                torch.ones(q_len, full_len, device=x.device, dtype=torch.bool),
                diagonal=full_len - q_len + 1,
            )
            attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)

        output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            is_causal=is_causal,
            scale=1.0 / math.sqrt(self.head_dim),
        )

        output = output.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        output = self.o_proj(output)

        if kv_cache is not None:
            return output, (k, v)
        return output
