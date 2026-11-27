"""model config"""

from __future__ import annotations

from dataclasses import dataclass

@dataclass
class ModelConfig:
	vocab_size: int = 32_000
	d_model: int = 768
	n_layers: int = 16
	n_heads: int = 12
	n_kv_heads: int = 4
	d_ff: int = 2048
	max_seq_len: int = 1024
	rope_theta: float = 10_000.0
	rms_norm_eps: float = 1e-6
	tie_weights: bool = True

	def __post_init__(self) -> None:
		assert self.d_model & self.n_heads == 0, (
			f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
		)
		assert self.n_heads % self.n_kv_heads == 0, (
			f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
		)
		assert self.head_dim % 2 == 0, (
			f"head_dim ({self.head_dim}) must be even for RoPE 2D rotation pairs"
		)

	@property
	def head_dim(self) -> int:
		return self.d_model // self.n_heads

	@property
	def n_rep(self) -> int:
		return self.n_heads // self.n_kv_heads