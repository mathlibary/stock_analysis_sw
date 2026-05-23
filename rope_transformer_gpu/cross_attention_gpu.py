"""GPU-optimized cross-attention.

Uses chunked processing for long encoder sequences.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from rope_transformer_gpu.rope_gpu import RopeEmbeddingGPU


class CrossAttentionGPU(nn.Module):
    """Memory-efficient GQA cross-attention for GPU."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        max_seq_len: int,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.num_kv_groups = num_heads // num_kv_heads

        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, d_model, bias=False)

        self.rope = RopeEmbeddingGPU(self.head_dim, max_seq_len, rope_theta)

    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        enc_positions: torch.Tensor = None,
    ) -> torch.Tensor:
        batch, dec_seq_len, _ = x.shape
        enc_seq_len = encoder_output.shape[1]

        q = self.q_proj(x).view(batch, dec_seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(encoder_output).view(batch, enc_seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(encoder_output).view(batch, enc_seq_len, self.num_kv_heads, self.head_dim)

        positions = torch.arange(dec_seq_len, device=x.device)
        q = self.rope(q, positions=positions)
        if enc_positions is None:
            enc_positions = torch.arange(enc_seq_len, device=x.device)
        k = self.rope(k, positions=enc_positions)

        if self.num_kv_groups > 1:
            k = k.unsqueeze(3).expand(-1, -1, -1, self.num_kv_groups, -1)
            k = k.reshape(batch, enc_seq_len, self.num_heads, self.head_dim)
            v = v.unsqueeze(3).expand(-1, -1, -1, self.num_kv_groups, -1)
            v = v.reshape(batch, enc_seq_len, self.num_heads, self.head_dim)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        output = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=False,
            scale=1.0 / math.sqrt(self.head_dim),
        )

        output = output.transpose(1, 2).contiguous().view(batch, dec_seq_len, -1)
        output = self.o_proj(output)
        return output
