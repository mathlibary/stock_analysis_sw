"""SwiGLU Feed-Forward Network.

SwiGLU(x) = (SiLU(x @ W_gate) * (x @ W_up)) @ W_down

All linear layers have no bias.
The intermediate dimension is d_ff (not 4*d_model as in the original Transformer).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward network as used in LLaMA/Mistral.

    Args:
        d_model: input/output dimension
        d_ff: intermediate dimension
    """

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Upcast to float32 only for half-precision inputs to avoid overflow
        if x.dtype in (torch.float16, torch.bfloat16):
            x_up = x.float()
        else:
            x_up = x
        gate = F.silu(self.gate_proj(x_up))
        up = self.up_proj(x_up)
        return self.down_proj(gate * up).type_as(x)
