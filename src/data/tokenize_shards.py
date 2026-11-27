"""Tokenize JSONL documents into memory-mappable uint16 binary shards (multi-core)."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator, List

import numpy as np
from tqdm import tqdm

from src.tokenizer.train_tokenizers import UnifiedTokenizer, load_tokenizer

_WORKER_TOK: UnifiedTokenizer | None = None

def _init_worker(tokenizer_dir: str) -> None:
	global _WORKER_TOK
	_WORKER_TOK = load_tokenizer(Path(tokenizer_dir))

def _encode_batch(lines: List[str]) -> tuple[np.ndarray, int]:
	"""encodes batch of jsonl lines into one contiguous uint16 array"""
	assert _WORKER_TOK is not None
	eos_id = _WORKER_TOK.eos_id
	all_ids: List[int] = []
	for line in lines:
		doc = json.loads(line)
		all_ids.extend(_WORKER_TOK.encode(doc["text"]))
		all_ids.append(eos_id)
	return np.asarray(all_ids, dtype=np.uint16), len(lines)

def _iter_batches(jsonl_path: Path, batch_size: int = 256) -> Iterator[List[str]]:
	batch: List[str] = []
	with jsonl_path.open("r", encoding="utf-8") as f:
		for line in f:
			batch.append(line)
			if len(batch) >= batch_size:
				yield batch
				batch = []
	if batch:
		yield batch

def write_split_shards(
	jsonl_path: Path,
	out_dir: Path,
	split_name: str,
	tokenizer_dir: Path,
	tok: UnifiedTokenizer,
	shard_tokens: int = 50_000_000,
	num_workers: int = 1,
	batch_size: int = 256,
) -> dict:
	if tok.vocab_size > np.iinfo(np.uint16).max:
		raise ValueError(f"vocab_size={tok.vocab_size} exceeds uint16 max (65535)")

	out_dir.mkdir(parents=True, exist_ok=True)

	shard_idx = 0
	buf = np.empty(shard_tokens, dtype=np.uint16)
	buf_pos = 0
	total_tokens = 0
	total_docs = 0
	shards_meta: List[dict] = []

	def flush_shard() -> None:
		nonlocal shard_idx, buf_pos
		if buf_pos == 0:
			return
		shard_path = out_dir / f"{split_name}_{shard_idx:03d}.bin"
		buf[:buf_pos].tofile(shard_path)
		shards_meta.append({"file": shard_path.name, "tokens": int(buf_pos)})
		shard_idx += 1
		buf_pos = 0

	def consume_array(arr: np.ndarray, n_docs: int) -> None:
		nonlocal buf_pos, total_tokens, total_docs
		total_docs += n_docs
		total_tokens += len(arr)
		offset = 0
		while offset < len(arr):
			space = shard_tokens - buf_pos
			take = min(space, len(arr) - offset)
			buf[buf_pos : buf_pos + take] = arr[offset : offset + take]
			buf_pos += take
			offset += take
			if buf_pos == shard_tokens:
				flush_shard()

	batches = _iter_batches(jsonl_path, batch_size=batch_size)
	if num_workers <= 1:
		_init_worker(str(tokenizer_dir))
		for batch in tqdm(batches, desc=f"Tokenize {split_name} ({tok.kind}, 1w)"):
			arr, n_docs = _encode_batch(batch)
			consume_array(arr, n_docs)
	else:
		with ProcessPoolExecutor(
			max_workers=num_workers,
			initializer=_init_worker,
			initargs=(str(tokenizer_dir),),
		) as ex:
			for arr, n_docs in tqdm(
				ex.map(_encode_batch, batches),
				desc=f"Tokenize {split_name} ({tok.kind}, {num_workers}w)"
			):
				consume_array(arr, n_docs)

	flush_shard()
	return {
		"split": split_name,
		"total_tokens": int(total_tokens),
		"total_docs": int(total_docs),
		"shards": shards_meta,
	}

def main() -> None:
	parser = argparse.ArgumentParser(description="Tokenize train/val JSONL into uint16 shards.")
	parser.add_argument("--data-dir", type=Path, required=True)
	parser.add_argument("--tokenizer-dir", type=Path, required=True)
	parser.add_argument("--out-dir", type=Path, required=True)
	parser.add_argument("--shard-tokens", type=int, default=50_000_000)
	parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
	args = parser.parse_args()

	tok = load_tokenizer(args.tokenizer_dir)
	train_meta = write_split_shards(
		args.data_dir / "train_raw.jsonl",
		args.out_dir,
		"train",
		args.tokenizer_dir,
		tok,
		shard_tokens=args.shard_tokens,
		num_workers=args.workers,
	)
	val_meta = write_split_shards(
		args.data_dir / "val_raw.jsonl",
		args.out_dir,
		"val",
		args.tokenizer_dir,
		tok,
		shard_tokens=args.shard_tokens,
		num_workers=args.workers,
	)

	meta = {
		"tokenizer_dir": str(args.tokenizer_dir),
		"tokenizer_kind": tok.kind,
		"vocab_size": tok.vocab_size,
		"eos_id": tok.eos_id,
		"pad_id": tok.pad_id,
		"dtype": "uint16",
		"splits": {"train": train_meta, "val": val_meta},
	}
	(args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
	print("\nSharding complete:")
	print(json.dumps(meta, indent=2))

if __name__ == "__main__":
	main()



















"""Tokenize JSONL documents into memory-mappable uint16 binary shards."""

# from __future__ import annotations

# import argparse
# import json
# from pathlib import Path
# from typing import List

# import numpy as np
# from tqdm import tqdm

# from src.tokenizer.train_tokenizers import UnifiedTokenizer, load_tokenizer

# def write_split_shards(
# 	jsonl_path: Path,
# 	out_dir: Path,
# 	split_name: str,
# 	tok: UnifiedTokenizer,
# 	shard_tokens: int = 50_000_000,
# ) -> dict:
# 	"""Encode `jsonl_path` line-by-line into `uint16` binary shards."""
# 	if tok.vocab_size > np.iinfo(np.uint16).max:
# 		raise ValueError(f"vocab_size={tok.vocab_size} exceeds uint16 max (65535).")

# 	out_dir.mkdir(parents=True, exist_ok=True)
# 	eos_id = tok.eos_id

# 	shard_idx = 0
# 	buf = np.empty(shard_tokens, dtype=np.uint16)
# 	buf_pos = 0
# 	total_tokens = 0
# 	total_docs = 0
# 	shards_meta: List[dict] = []

# 	def flush_shard() -> None:
# 		nonlocal shard_idx, buf_pos
# 		if buf_pos == 0:
# 			return
# 		shard_path = out_dir / f"{split_name}_{shard_idx:03d}.bin"
# 		buf[:buf_pos].tofile(shard_path)
# 		shards_meta.append({"file": shard_path.name, "tokens": int(buf_pos)})
# 		shard_idx += 1
# 		buf_pos = 0

# 	with jsonl_path.open("r", encoding="utf-8") as f:
# 		for line in tqdm(f, desc=f"Tokenize {split_name} ({tok.kind})"):
# 			doc = json.loads(line)
# 			ids = tok.encode(doc["text"])
# 			ids.append(eos_id)
# 			total_docs += 1
# 			total_tokens += len(ids)

# 			arr = np.asarray(ids, dtype=np.uint16)
# 			offset = 0
# 			while offset < len(arr):
# 				space = shard_tokens - buf_pos
# 				take = min(space, len(arr) - offset)
# 				buf[buf_pos : buf_pos + take] = arr[offset : offset + take]
# 				buf_pos += take
# 				offset += take
# 				if buf_pos == shard_tokens:
# 					flush_shard()

# 	flush_shard()
# 	return {
# 		"split": split_name,
# 		"total_tokens": int(total_tokens),
# 		"total_docs": int(total_docs),
# 		"shards": shards_meta,
# 	}

# def main() -> None:
# 	parser = argparse.ArgumentParser(description="Tokenize train/val JSONL into uint16 shards.")
# 	parser.add_argument("--data-dir", type=Path, required=True)
# 	parser.add_argument("--tokenizer-dir", type=Path, required=True)
# 	parser.add_argument("--out-dir", type=Path, required=True)
# 	parser.add_argument("--shard-tokens", type=int, default=50_000_000)
# 	args = parser.parse_args()

# 	tok = load_tokenizer(args.tokenizer_dir)
# 	train_meta = write_split_shards(
# 		args.data_dir / "train_raw.jsonl",
# 		args.out_dir,
# 		"train",
# 		tok,
# 		shard_tokens=args.shard_tokens,
# 	)
# 	val_meta = write_split_shards(
# 		args.data_dir / "val_raw.jsonl",
# 		args.out_dir,
# 		"val",
# 		tok,
# 		shard_tokens=args.shard_tokens,
# 	)

# 	meta = {
# 		"tokenizer_dir": str(args.tokenizer_dir),
# 		"tokenizer_kind": tok.kind,
# 		"vocab_size": tok.vocab_size,
# 		"eos_id": tok.eos_id,
# 		"pad_id": tok.pad_id,
# 		"dtype": "uint16",
# 		"splits": {"train": train_meta, "val": val_meta},
# 	}
# 	(args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
# 	print("\nSharding complete:")
# 	print(json.dumps(meta, indent=2))

# if __name__ == "__main__":
# 	main()
