import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (LLaMA-style).

    RMSNorm(x) = x * weight / sqrt(mean(x^2) + eps)

    Unlike LayerNorm, RMSNorm does not subtract the mean and has no bias term.
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., d_model)
        rms = torch.sqrt(torch.mean(x.float() ** 2, dim=-1, keepdim=True) + self.eps)
        x_normed = (x.float() / rms).type_as(x)
        return x_normed * self.weight
