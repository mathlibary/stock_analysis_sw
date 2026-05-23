"""GPU-optimized RoPE with fused operations.

Uses the same mathematical implementation as the CPU version
but structured for better GPU memory access patterns.
"""

import torch
import torch.nn as nn

from rope_transformer.rope import precompute_freqs_cis, _detect_seq_len


class RopeEmbeddingGPU(nn.Module):
    """Fused RoPE: memory-efficient rotation for GPU execution."""

    def __init__(self, head_dim: int, max_seq_len: int, rope_theta: float = 10000.0):
        super().__init__()
        cos, sin = precompute_freqs_cis(head_dim, max_seq_len, rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor = None) -> torch.Tensor:
        if positions is None:
            seq_len = _detect_seq_len(x)
            positions = torch.arange(seq_len, device=x.device)
        return _apply_rope_gpu(x, self.cos, self.sin, positions)


def _apply_rope_gpu(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """GPU-optimized RoPE: same math, optimized memory layout."""
    *leading_dims, head_dim = x.shape
    half = head_dim // 2

    cos_pos = cos[positions]
    sin_pos = sin[positions]

    x_reshaped = x.reshape(*leading_dims, half, 2)
    x0 = x_reshaped[..., 0]
    x1 = x_reshaped[..., 1]

    ndim = x0.dim()
    if ndim >= 3:
        cos_pos = cos_pos.unsqueeze(0)
        sin_pos = sin_pos.unsqueeze(0)
        for _ in range(ndim - 3):
            cos_pos = cos_pos.unsqueeze(2)
            sin_pos = sin_pos.unsqueeze(2)

    x_rotated_0 = x0 * cos_pos - x1 * sin_pos
    x_rotated_1 = x0 * sin_pos + x1 * cos_pos

    x_rotated = torch.stack([x_rotated_0, x_rotated_1], dim=-1)
    return x_rotated.reshape(*leading_dims, head_dim)
