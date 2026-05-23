"""Cross-Attention with GQA and RoPE.

Decoder cross-attention: Q from decoder, K/V from encoder output.
RoPE is applied to both Q and K (with their respective position encodings).
No causal mask (decoder can attend to all encoder positions).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import RopeEmbedding


class CrossAttention(nn.Module):
    """GQA cross-attention: decoder queries attend to encoder key/values.

    Args:
        d_model: model dimension
        num_heads: number of query heads
        num_kv_heads: number of key/value heads
        max_seq_len: maximum sequence length for RoPE
        rope_theta: RoPE frequency base
    """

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

        # Q from decoder, K/V from encoder
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, d_model, bias=False)

        self.rope = RopeEmbedding(self.head_dim, max_seq_len, rope_theta)

    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        enc_positions: torch.Tensor = None,
        kv_cache: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: decoder hidden state (batch, dec_seq_len, d_model)
            encoder_output: encoder hidden state (batch, enc_seq_len, d_model)
            enc_positions: optional encoder position indices
            kv_cache: optional precomputed encoder K/V cache

        Returns:
            output (batch, dec_seq_len, d_model)
        """
        batch, dec_seq_len, _ = x.shape
        enc_seq_len = encoder_output.shape[1]

        q = self.q_proj(x).view(batch, dec_seq_len, self.num_heads, self.head_dim)

        # K/V from encoder
        k = self.k_proj(encoder_output).view(batch, enc_seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(encoder_output).view(batch, enc_seq_len, self.num_kv_heads, self.head_dim)

        # Apply RoPE: Q gets decoder positions, K gets encoder positions
        dec_positions = torch.arange(dec_seq_len, device=x.device)
        if enc_positions is None:
            enc_positions = torch.arange(enc_seq_len, device=x.device)
        q = self.rope(q, positions=dec_positions)
        k = self.rope(k, positions=enc_positions)

        # Expand K/V heads for GQA
        if self.num_kv_groups > 1:
            k = k.unsqueeze(3).expand(-1, -1, -1, self.num_kv_groups, -1)
            k = k.reshape(batch, enc_seq_len, self.num_heads, self.head_dim)
            v = v.unsqueeze(3).expand(-1, -1, -1, self.num_kv_groups, -1)
            v = v.reshape(batch, enc_seq_len, self.num_heads, self.head_dim)

        # Transpose to (B, H, S, D)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Cross-attention: no causal mask
        output = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=False,
            scale=1.0 / math.sqrt(self.head_dim),
        )

        output = output.transpose(1, 2).contiguous().view(batch, dec_seq_len, -1)
        output = self.o_proj(output)
        return output
