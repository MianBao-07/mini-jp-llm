"""Grouped-Query Attention (GQA) with RoPE, KV-cache, and PyTorch SDPA."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.config import ModelConfig
from src.model.rope import apply_rope

KVCache = Tuple[torch.Tensor, torch.Tensor]


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
	"""Expand [B, H_kv, T, D] -> [B, H_kv * n_rep, T, D] without extra memory during expand."""
	if n_rep == 1:
		return x
	b, h_kv, t, d = x.shape
	return x[:, :, None, :, :].expand(b, h_kv, n_rep, t, d).reshape(b, h_kv * n_rep, t, d)

class GroupedQueryAttention(nn.Module):
	def __init__(self, cfg: ModelConfig) -> None:
		super().__init__()
		self.n_heads = cfg.n_heads
		self.n_kv_heads = cfg.n_kv_heads
		self.n_rep = cfg.n_rep
		self.head_dim = cfg.head_dim

		self.wq = nn.Linear(cfg.d_model, self.n_heads * self.head_dim, bias=False)
		self.wk = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
		self.wv = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
		self.wo = nn.Linear(self.n_heads * self.head_dim, cfg.d_model, bias=False)

	def forward(
		self,
		x: torch.Tensor,
		cos: torch.Tensor,
		sin: torch.Tensor,
		past_kv: Optional[KVCache] = None,
	) -> Tuple[torch.Tensor, KVCache]:
		b, t, _ = x.shape

		q = self.wq(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
		k = self.wk(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
		v = self.wv(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

		# rotate q and k before append to kvcache
		q, k = apply_rope(q, k, cos, sin)

		if past_kv is not None:
			past_k, past_v = past_kv
			k = torch.cat((past_k, k), dim=2)
			v = torch.cat((past_v, v), dim=2)

		present_kv: KVCache = (k, v)

		# repeat kv heads only after caching so cache mem stays smol
		k_exp = repeat_kv(k, self.n_rep)
		v_exp = repeat_kv(v, self.n_rep)

		t_total = k_exp.shape[2]
		if past_kv is None:
			# standard training / prompt prefill: flashattention-compatible casual mask
			out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
		elif t == 1:
			# single-step decoding, new token can attend all cached tokens
			out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
		else:
			# multi token chunk appends onto existing cache
			past_len = t_total - t
			q_idx = torch.arange(past_len, t_total, device=x.device)[:, None]
			k_idx = torch.arange(t_total, device=x.device)[None, :]
			attn_mask = k_idx <= q_idx
			out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask)

		# merge heads back
		out = out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
		return self.wo(out), present_kv


