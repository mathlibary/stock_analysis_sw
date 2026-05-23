"""Rotary Position Embedding (RoPE) implementation.

RoPE encodes position information by rotating pairs of dimensions in the complex plane.
For a head of dimension d, the rotation angles are:
    theta_i = rope_theta^(-2i/d) for i in [0, d/2)
"""

import torch
import torch.nn as nn


def precompute_freqs_cis(head_dim: int, max_seq_len: int, rope_theta: float = 10000.0):
    """Precompute cos and sin frequency tables for all positions.

    Returns (max_seq_len, head_dim//2) tensors of cos and sin values.
    """
    freqs = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, freqs)  # (max_seq_len, head_dim//2)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    return cos, sin


class RopeEmbedding(nn.Module):
    """RoPE module that caches cos/sin frequency tables.

    Applied to query and key tensors in attention.
    NOT applied to value tensors.
    """

    def __init__(self, head_dim: int, max_seq_len: int, rope_theta: float = 10000.0):
        super().__init__()
        cos, sin = precompute_freqs_cis(head_dim, max_seq_len, rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor = None) -> torch.Tensor:
        """Apply RoPE to input tensor.

        Args:
            x: (batch, seq_len, num_heads, head_dim) or (batch, seq_len, head_dim)
            positions: optional position indices. If None, sequential positions
                       0..seq_len-1 are used (seq_len at dim 1, or dim 0 for 2D).

        Returns:
            tensor of same shape as x, rotated by position-dependent angles.
        """
        if positions is None:
            seq_len = _detect_seq_len(x)
            positions = torch.arange(seq_len, device=x.device)
        return apply_rope(x, self.cos, self.sin, positions)


def _detect_seq_len(x: torch.Tensor) -> int:
    """Detect the sequence length dimension from x's shape.

    Convention:
      - 2D: (seq_len, head_dim)      → dim 0
      - 3D+: (batch, seq_len, ...)    → dim 1
    """
    if x.dim() <= 2:
        return x.shape[0]
    return x.shape[1]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
               positions: torch.Tensor = None) -> torch.Tensor:
    """Apply rotary position embedding to x.

    Rotates pairs of the last dimension: for each position pos,
        x[..., pos, 2i]   = x[..., pos, 2i] * cos(pos,i) - x[..., pos, 2i+1] * sin(pos,i)
        x[..., pos, 2i+1] = x[..., pos, 2i] * sin(pos,i) + x[..., pos, 2i+1] * cos(pos,i)

    Args:
        x: input tensor, last dimension is head_dim (must be even).
        cos, sin: precomputed (max_seq_len, head_dim//2) frequency tables.
        positions: (seq_len,) integer position indices. If None, auto-detected.

    Returns:
        rotated tensor of same shape as x.
    """
    *leading_dims, head_dim = x.shape
    if head_dim % 2 != 0:
        raise ValueError(
            f"head_dim must be even for RoPE, got {head_dim}. "
            f"Use an even head_dim (d_model/num_heads must be even)."
        )
    half = head_dim // 2

    if positions is None:
        seq_len = _detect_seq_len(x)
        positions = torch.arange(seq_len, device=x.device)

    # Gather cos/sin for the requested positions: (seq_len, half)
    cos_pos = cos[positions]
    sin_pos = sin[positions]

    # Reshape x to pair format: (..., half, 2)
    # Then split into even/odd parts: x0, x1 each (..., seq_len, half)
    x_reshaped = x.reshape(*leading_dims, half, 2)
    x0 = x_reshaped[..., 0]
    x1 = x_reshaped[..., 1]

    # Broadcast cos/sin to match x0: insert 1s at batch dim (0)
    # and between seq_len and half for any extra dims (e.g. num_heads)
    ndim = x0.dim()
    if ndim >= 3:
        cos_pos = cos_pos.unsqueeze(0)   # batch dim: (1, seq_len, half)
        sin_pos = sin_pos.unsqueeze(0)
        for _ in range(ndim - 3):
            cos_pos = cos_pos.unsqueeze(2)  # insert between seq_len and half
            sin_pos = sin_pos.unsqueeze(2)

    # Apply rotation: [x0, x1] → [x0*cos - x1*sin, x0*sin + x1*cos]
    x_rotated_0 = x0 * cos_pos - x1 * sin_pos
    x_rotated_1 = x0 * sin_pos + x1 * cos_pos

    x_rotated = torch.stack([x_rotated_0, x_rotated_1], dim=-1)
    return x_rotated.reshape(*leading_dims, head_dim)
