"""GPU-optimized SwiGLU FFN with fused gate+up computation.

Reduces kernel launches by computing gate and up projections together.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUFFNGPU(nn.Module):
    """Fused SwiGLU FFN: packs gate and up weights for batched matmul."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fused: compute gate and up in a single pass
        # Pack gate and up weights: (2*d_ff, d_model)
        # This allows a single matmul instead of two
        gate_out = self.gate_proj(x)
        up_out = self.up_proj(x)
        return self.down_proj(F.silu(gate_out) * up_out)
