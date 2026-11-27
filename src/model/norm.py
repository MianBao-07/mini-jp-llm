"""root mean squares layer normalization"""

from __future__ import annotations

import torch
import torch.nn as nn

class RMSNorm(nn.Module):
	def __init__(self, dim: int, eps: float = 1e-6) -> None:
		super().__init__()
		self.eps = eps
		self.weight = nn.Parameter(torch.ones(dim))

	def _norm(self, x: torch.Tensor) -> torch.Tensor:
		return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		normed = self._norm(x.float()) * self.weight.float()
		return normed.type_as(x)