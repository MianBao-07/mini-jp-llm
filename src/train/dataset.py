"""Memory-mapped uint16 token shard loader for LLM pre-training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

class TokenShardDataset:
	"""Samples random (x, y) next-token windows directly from uint16 .bin shards."""

	def __init__(self, shard_dir: Path, split: str, seq_len: int) -> None:
		self.shard_dir = Path(shard_dir)
		self.split = split
		self.seq_len = seq_len

		meta = json.loads((self.shard_dir / "meta.json").read_text(encoding="utf-8"))
		split_info = meta["splits"][split]
		self.vocab_size: int = int(meta["vocab_size"])
		self.total_tokens: int(split_info["total_tokens"])

		self.shards: List[np.memmap] = []
		weights: List[int] = []
		for entry in split_info["shards"]:
			path = self.shard_dir / entry["file"]
			mm = np.memmap(path, dtype=np.uint16, mode="r")
			if len(mm) <= seq_len:
				raise ValueError(
					f"Shard {path.name} has {len(mm)} tokens must exceed seq_len={seq_len}"
				)
			self.shards.append(mm)
			weights.append(len(mm) - seq_len)

		probs = np.asarray(weights, dtype=np.float64)
		self.shard_probs = probs / probs.sum()

	def sample_batch(
		self,
		batch_size: int,
		device: torch.device,
		rng: np.random.Generator | None = None,
	) -> Tuple[torch.Tensor, torch.Tensor]:
		"""Return (x, y) tensors of shape [batch_size, seq_len] with dtype torch.long."""
		gen = rng if rng is not None else np.random.default_rng()
		shard_indices = gen.choice(len(self.shards), size=batch_size, p=self.shard_probs)

		xs = np.empty((batch_size, self.seq_len), dtype=np.int64)
		ys = np.empty((batch_size, self.seq_len), dtype=np.int64)

		for i, s_idx in enumerate(shard_indices):
			shard = self.shards[int(s_idx)]
			start = int(gen.integers(0, len(shard) - self.seq_len))
			chunk = shard[start : start + self.seq_len + 1]
			xs[i] = chunk[:-1]
			ys[i] = chunk[1:]

		x_t = torch.from_numpy(xs)
		y_t = torch.from_numpy(ys)
		if device.type == "cuda":
			x_t = x_t.pin_memory().to(device, non_blocking=True)
			y_t = y_t.pin_memory().to(device, non_blocking=True)
		else:
			x_t = x_t.to(device)
			y_t = y_t.to(device)
		return x_t, y_t

