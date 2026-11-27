"""rotary position embeddings"""

from __future__ import annotations
from typing import Tuple

import torch
import torch.nn as nn

def rotate_half(x: torch.Tensor) -> torch.Tensor:
	half = x.shape[-1] // 2
	x1 = x[..., :half]
	x2 = x[..., half:]
	return torch.cat((-x2, x1), dim=-1)

class RotaryEmbedding(nn.Module):
	def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10_000.0) -> None:
		super().__init__()
		if head_dim % 2 != 0:
			raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")

		inv_freq = 1.0 / (
			theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
		)
		# positions shape: [head_dim // 2]
		positions = torch.arange(max_seq_len, dtype=torch.float32)
		#freqs shape: [max_seq_len, head_dim // 2]
		freqs = torch.outer(positions, inv_freq)
		# dupe across last dim to match [x1, x2] layout
		emb = torch.cat((freqs, freqs), dim=-1)

		self.register_buffer("cos_cached", emb.cos(), persistent=False)
		self.register_buffer("sin_cached", emb.sin(), persistent=False)

	def forward(self, seq_len: int, start_pos: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
		end_pos = start_pos + seq_len
		if end_pos > self.cos_cached.shape[0]:
			raise ValueError(
				f"Sequence end ({end_pos}) exceeds max_seq_len ({self.cos_cached.shape[0]})"
			)
		cos = self.cos_cached[start_pos:end_pos].unsqueeze(0).unsqueeze(0)
		sin = self.sin_cached[start_pos:end_pos].unsqueeze(0).unsqueeze(0)
		return cos, sin

def apply_rope(
	q: torch.Tensor,
	k: torch.Tensor,
	cos: torch.Tensor,
	sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
	q_rot = (q.float() * cos + rotate_half(q.float()) * sin).type_as(q)
	k_rot = (k.float() * cos + rotate_half(k.float()) * sin).type_as(k)
	return q_rot, k_rot