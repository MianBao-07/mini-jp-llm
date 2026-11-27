"""Full Llama-style decoder only transformer (minillm)"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.attention import GroupedQueryAttention, KVCache
from src.model.config import ModelConfig
from src.model.mlp import SwiGLU
from src.model.norm import RMSNorm
from src.model.rope import RotaryEmbedding

class TransformerBlock(nn.Module):
	def __init__(self, cfg: ModelConfig) -> None:
		super().__init__()
		self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
		self.attn = GroupedQueryAttention(cfg)
		self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
		self.mlp = SwiGLU(cfg)

	def forward(
		self,
		x: torch.Tensor,
		cos: torch.Tensor,
		sin: torch.Tensor,
		past_kv: Optional[KVCache] = None,
	) -> Tuple[torch.Tensor, KVCache]:
		attn_out, present_kv = self.attn(self.attn_norm(x), cos, sin, past_kv=past_kv)
		x = x + attn_out
		x = x + self.mlp(self.ffn_norm(x))
		return x, present_kv

class MiniLLM(nn.Module):
	def __init__(self, cfg: ModelConfig) -> None:
		super().__init__()
		self.cfg = cfg

		self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
		self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
		self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
		self.norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
		self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

		self.apply(self._init_weights)

		# depth-scaled init on residual output projections
		res_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
		for layer in self.layers:
			nn.init.normal_(layer.attn.wo.weight, mean=0.0, std=res_std)
			nn.init.normal_(layer.mlp.w_down.weight, mean=0.0, std=res_std)

		# tie input embedding and output lm head after init so both sahre same tensor
		if cfg.tie_weights:
			self.lm_head.weight = self.tok_emb.weight

	@staticmethod
	def _init_weights(module: nn.Module) -> None:
		if isinstance(module, nn.Linear):
			nn.init.normal_(module.weight, mean=0.0, std=0.02)
		elif isinstance(module, nn.Embedding):
			nn.init.normal_(module.weight, mean=0.0, std=0.02)

	def count_parameters(self) -> int:
		# pytorch .parameter() automatic dedupes weight tied tensor
		return sum(p.numel() for p in self.parameters())

	def forward(
		self,
		input_ids: torch.Tensor,
		targets: Optional[torch.Tensor] = None,
		past_kvs: Optional[List[KVCache]] = None,
		start_pos: int = 0,
	) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[KVCache]]:
		_, seq_len = input_ids.shape
		x = self.tok_emb(input_ids)
		cos, sin = self.rope(seq_len=seq_len, start_pos=start_pos)

		present_kvs: List[KVCache] = []
		for i, layer in enumerate(self.layers):
			layer_past = None if past_kvs is None else past_kvs[i]
			x, present_kv = layer(x, cos, sin, past_kv=layer_past)
			present_kvs.append(present_kv)

		x = self.norm(x)
		logits = self.lm_head(x)

		loss: Optional[torch.Tensor] = None
		if targets is not None:
			loss = F.cross_entropy(
				logits.reshape(-1, self.cfg.vocab_size),
				targets.reshape(-1),
			)

		return logits, loss, present_kvs

	@torch.no_grad()
	def generate(
		self,
		prompt_ids: torch.Tensor,
		max_new_tokens: int,
		temperature: float = 0.8,
		top_k: int = 50,
	) -> torch.Tensor:
		"""autoregressive decoding using kvcache"""
		self.eval()
		generated = prompt_ids

		# run entire prompt once to populate kvcache
		logits, _, past_kvs = self(generated, past_kvs=None, start_pos=0)
		start_pos = generated.shape[1]

		# decode -> feed 1 tok at a time using cache k, v
		for _ in range(max_new_tokens):
			if start_pos >= self.cfg.max_seq_len:
				break
			next_logits = logits[:, -1, :]
			if temperature <= 0.0:
				next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
			else:
				next_logits = next_logits / temperature
				if top_k > 0:
					vals, _ = torch.topk(next_logits, min(top_k, next_logits.shape[-1]))
					next_logits[next_logits < vals[:, [-1]]] = float("-inf")
				probs = F.softmax(next_logits, dim=-1)
				next_token = torch.multinomial(probs, num_samples=1)

			generated = torch.cat((generated, next_token), dim=1)
			logits, _, past_kvs = self(next_token, past_kvs=past_kvs, start_pos=start_pos)
			start_pos += 1

		return generated