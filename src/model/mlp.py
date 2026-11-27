"""SwiGLU Feed-Forward Network"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.config import ModelConfig

class SwiGLU(nn.Module):
	def __init__(self, cfg: ModelConfig) -> None:
		super().__init__()
		self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias =False)
		self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
		self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


