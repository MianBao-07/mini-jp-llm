"""From-scratch LLM pre-training loop (BF16 autocast, grad accum, cosine LR, checkpointing)."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from src.model.config import ModelConfig
from src.model.transformer import MiniLLM
from src.train.dataset import TokenShardDataset


@dataclass
class TrainConfig:
	shard_dir: str
	out_dir: str
	max_steps: int = 12_000
	warmup_steps: int = 400
	micro_batch_size: int = 32
	grad_accum_steps: int = 8
	seq_len: int = 1024
	max_lr: float = 3e-4
	min_lr: float = 3e-5
	weight_decay: float = 0.1
	grad_clip: float = 1.0
	eval_interval: int = 250
	eval_batches: int = 20
	log_interval: int = 10
	save_interval: int = 1000
	seed: int = 42
	resume_from: str | None = None

def get_lr(step: int, cfg: TrainConfig) -> float:
	"""Linear warmup followed by cosine decay down to min_lr."""
	if step < cfg.warmup_steps:
		return cfg.max_lr * (step + 1) / max(cfg.warmup_steps, 1)
	if step >= cfg.max_steps:
		return cfg.min_lr
	progress = (step - cfg.warmup_steps) / max(cfg.max_steps - cfg.warmup_steps, 1)
	cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
	return cfg.min_lr + cosine * (cfg.max_lr - cfg.min_lr)

def build_optimizer(
	model: MiniLLM,
	lr: float,
	weight_decay: float,
	device: torch.device,
) -> torch.optim.AdamW:
	"""Apply weight decay to 2D+ matrices only; exclude 1D RMSNorm scales."""
	decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
	nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]

	groups = [
		{"params": decay_params, "weight_decay": weight_decay},
		{"params": nodecay_params, "weight_decay": 0.0},
	]
	use_fused = device.type == "cuda"
	return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)

@torch.no_grad()
def evaluate_val(
	model: MiniLLM,
	val_ds: TokenShardDataset,
	batch_size: int,
	num_batches: int,
	device: torch.device,
	autocast_ctx,
) -> float:
	model.eval()
	val_rng = np.random.default_rng(1234)
	losses = []
	for _ in range(num_batches):
		x, y = val_ds.sample_batch(batch_size, device=device, rng=val_rng)
		with autocast_ctx:
			_, loss, _ = model(x, targets=y)
		assert loss is not None
		losses.append(loss.item())
	model.train()
	return float(np.mean(losses))

def save_checkpoint(
	path: Path,
	model: MiniLLM,
	optimizer: torch.optim.Optimizer,
	step: int,
	tokens_seen: int,
	model_cfg: ModelConfig,
	train_cfg: TrainConfig,
) -> None:
	raw_model = getattr(model, "_orig_mod", model)
	torch.save(
		{
			"step": step,
			"tokens_seen": tokens_seen,
			"model_state": raw_model.state_dict(),
			"optimizer_state": optimizer.state_dict(),
			"model_cfg": asdict(model_cfg),
			"train_cfg": asdict(train_cfg),
		},
		path,
	)

def train(model_cfg: ModelConfig, train_cfg: TrainConfig) -> None:
	torch.manual_seed(train_cfg.seed)
	train_rng = np.random.default_rng(train_cfg.seed)

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	out_dir = Path(train_cfg.out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)

	train_ds = TokenShardDataset(Path(train_cfg.shard_dir), split="train", seq_len=train_cfg.seq_len)
	val_ds = TokenShardDataset(Path(train_cfg.shard_dir), split="val", seq_len=train_cfg.seq_len)

	model_cfg.vocab_size = train_ds.vocab_size
	model_cfg.max_seq_len = max(model_cfg.max_seq_len, train_cfg.seq_len)\

	model = MiniLLM(model_cfg).to(device)
	optimizer = build_optimizer(model, train_cfg.max_lr, train_cfg.weight_decay, device)

	autocast_ctx = (
		torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
		if device.type == "cuda"
		else contextlib.nullcontext()
	)

	tokens_per_step = train_cfg.micro_batch_size * train_cfg.grad_accum_steps * train_cfg.seq_len
	print(
		f"Device: {device} | Params: {model.count_parameters():,} | "
		f"Tokens/step: {tokens_per_step:,} | Total target tokens: {tokens_per_step * train_cfg.max_steps:,}"
	)

	start_step = 0
	tokens_seen = 0
	if train_cfg.resume_from:
		ckpt = torch.load(train_cfg.resume_from, map_location=device, weights_only=False)
		model.load_state_dict(ckpt["model_state"])
		optimizer.load_state_dict(ckpt["optimizer_state"])
		start_step = int(ckpt["step"])
		tokens_seen = int(ckpt["tokens_seen"])
		train_rng = np.random.default_rng(train_cfg.seed + start_step)
		print(f"Resumed from {train_cfg.resume_from} at step={start_step} (tokens_seen={tokens_seen:,})")

	metrics_path = out_dir / "metrics.jsonl"
	best_val_loss = float("inf")

	if device.type == "cuda":
		torch.set_float32_matmul_precision("high")
		model = torch.compile(model)

	model.train()
	for step in range(start_step + 1, train_cfg.max_steps + 1):
		t0 = time.perf_counter()
		lr = get_lr(step - 1, train_cfg)
		for group in optimizer.param_groups:
			group["lr"] = lr

		optimizer.zero_grad(set_to_none=True)
		accum_loss = 0.0

		for _ in range(train_cfg.grad_accum_steps):
			x, y = train_ds.sample_batch(train_cfg.micro_batch_size, device=device, rng=train_rng)
			with autocast_ctx:
				_, loss, _ = model(x, targets=y)
			assert loss is not None
			(loss / train_cfg.grad_accum_steps).backward()
			accum_loss += loss.item() / train_cfg.grad_accum_steps

		grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip).item()
		optimizer.step()

		tokens_seen += tokens_per_step
		dt = time.perf_counter() - t0
		tok_per_sec = tokens_per_step / max(dt, 1e-6)

		record = {
			"step": step,
			"tokens_seen": tokens_seen,
			"train_loss": round(accum_loss, 4),
			"lr": lr,
			"grad_norm": round(grad_norm, 4),
			"tok_per_sec": round(tok_per_sec, 1),
		}

		if step == 1 or step % train_cfg.eval_interval == 0 or step == train_cfg.max_steps:
			val_loss = evaluate_val(
				model, val_ds, train_cfg.micro_batch_size, train_cfg.eval_batches, device, autocast_ctx
			)
			record["val_loss"] = round(val_loss, 4)
			record["val_ppl"] = round(math.exp(min(val_loss, 20.0)), 2)
			if val_loss < best_val_loss:
				best_val_loss = val_loss
				save_checkpoint(out_dir / "ckpt_best.pt", model, optimizer, step, tokens_seen, model_cfg, train_cfg)

		if step == 1 or step % train_cfg.log_interval == 0 or "val_loss" in record:
			val_str = f" | val_loss={record['val_loss']:.4f} (ppl={record['val_ppl']:.2f})" if "val_loss" in record else ""
			print(
				f"step {step:5d}/{train_cfg.max_steps} | loss={accum_loss:.4f}{val_str} | "
				f"lr={lr:.2e} | gnorm={grad_norm:.2f} | {tok_per_sec:,.0f} tok/s"
			)
			with metrics_path.open("a", encoding="utf-8") as f:
				f.write(json.dumps(record) + "\n")

		if step % train_cfg.save_interval == 0 or step == train_cfg.max_steps:
			save_checkpoint(out_dir / "ckpt_latest.pt", model, optimizer, step, tokens_seen, model_cfg, train_cfg)

def main() -> None:
	parser = argparse.ArgumentParser(description="Pretrain minillm on uint16 token shards")
	parser.add_argument("--preset", choices=["smoke", "125m"], default="smoke")
	parser.add_argument("--shard-dir", type=Path, required=True)
	parser.add_argument("--out-dir", type=Path, required=True)
	parser.add_argument("--max-steps", type=int, default=None)
	parser.add_argument("--resume", type=Path, default=None, help="checkpoint for continuation")
	args = parser.parse_args()

	if args.preset == "smoke":
		model_cfg = ModelConfig(
			vocab_size=4000, d_model=128, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=256, max_seq_len=128
		)
		train_cfg = TrainConfig(
			shard_dir=str(args.shard_dir),
			out_dir=str(args.out_dir),
			max_steps=args.max_steps or 20,
			warmup_steps=5,
			micro_batch_size=4,
			grad_accum_steps=2,
			seq_len=64,
			max_lr=1e-3,
			min_lr=1e-4,
			eval_interval=10,
			eval_batches=4,
			log_interval=5,
			save_interval=20,
		)
	else:
		model_cfg = ModelConfig()
		train_cfg = TrainConfig(
			shard_dir=str(args.shard_dir),
			out_dir=str(args.out_dir),
			max_steps=args.max_steps or 12_000,
		)
	if args.resume is not None:
		train_cfg.resume_from = str(args.resume)
	train(model_cfg, train_cfg)

if __name__ == "__main__":
	main()