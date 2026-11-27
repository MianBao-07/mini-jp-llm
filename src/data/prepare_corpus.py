"""Stream, filter, and balance a Japanese-English corpus into train/val JSONL splits.

Corpus mix (by UTF-8 byte budget):
- 30% Japanese Wikipedia  (wikimedia/wikipedia, 20231101.ja)
- 30% Japanese Web        (HuggingFaceFW/fineweb-2, jpn_Jpan, language_score >= 0.85)
- 30% English Educational (HuggingFaceFW/fineweb-edu, sample-10BT, int_score >= 3)
- 10% Bilingual Parallel  (Helsinki-NLP/opus-100, en-ja, packed into ~2k char blocks)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, Iterator, List

from datasets import load_dataset
from tqdm import tqdm

PRESET_TOTAL_MB: Dict[str, float] = {
	"smoke": 2.0,
	"dev": 200.0,
	"full": 7500.0,
}

SOURCE_RATIOS: Dict[str, float] ={
	"jp_wiki": 0.30,
	"jp_web": 0.30,
	"en_edu": 0.30,
	"bi_opus": 0.10,
}

def _is_val_doc(text: str, val_mod: int = 100) -> bool:
	"""deterministic 1% validation split based on SHA-256 of paper."""
	digest = hashlib.sha256(text.encode("utf-8")).digest()
	return int.from_bytes(digest[:4], "little") % val_mod == 0

def _stream_jp_wiki() -> Iterator[str]:
	ds = load_dataset("wikimedia/wikipedia", "20231101.ja", split="train", streaming=True)
	for row in ds:
		text = (row.get("text") or "").strip()
		title = (row.get("title") or "").strip()
		if len(text) < 200:
			continue
		yield f"{title}\n\n{text}" if title else text

def _stream_jp_web(min_lang_score: float = 0.85) -> Iterator[str]:
	ds = load_dataset("HuggingFaceFW/fineweb-2", "jpn_Jpan", split="train", streaming=True)
	for row in ds:
		if float(row.get("language_score") or 0.0) < min_lang_score:
			continue
		text = (row.get("text") or "").strip()
		if len(text) < 150:
			continue
		yield text

def _stream_en_edu(min_int_score: int = 3) -> Iterator[str]:
	ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
	for row in ds:
		if float(row.get("int_score") or 0) < min_int_score:
			continue
		text = (row.get("text") or "").strip()
		if len(text) < 150:
			continue
		yield text

def _stream_bi_opus(block_chars: int = 2000) -> Iterator[str]:
	ds = load_dataset("Helsinki-NLP/opus-100", "en-ja", split="train", streaming=True)
	buffer: List[str] = []
	cur_len = 0
	flip = False

	for row in ds:
		pair = row.get("translation") or {}
		en = (pair.get("en") or "").strip()
		ja = (pair.get("ja") or "").strip()
		if len(en) < 8 or len(ja) < 4:
			continue
		ratio = len(en) / max(len(ja), 1)
		if ratio < 0.5 or ratio > 6.0:
			continue

		block = f"Japanese: {ja}\nEnglish: {en}" if flip else f"English: {en}\nJapanese: {ja}"
		flip = not flip
		buffer.append(block)
		cur_len += len(block)

		if cur_len >= block_chars:
			yield "\n\n".join(buffer)
			buffer.clear()
			cur_len = 0

	if buffer:
		yield "\n\n".join(buffer)

def build_corpus(
	out_dir: Path,
	total_mb: float,
	tok_sample_mb: float = 150.0,
	shuffle_buffer: int = 2048,
	seed: int = 42,
) -> None:
	out_dir.mkdir(parents=True, exist_ok=True)
	total_bytes = int(total_mb * 1024 * 1024)
	targets = {name: int(total_bytes * ratio) for name, ratio in SOURCE_RATIOS.items()}
	collected = {name: 0 for name in SOURCE_RATIOS}

	streams = {
		"jp_wiki": _stream_jp_wiki(),
		"jp_web": _stream_jp_web(),
		"en_edu": _stream_en_edu(),
		"bi_opus": _stream_bi_opus(),
	}
	exhausted = {name: False for name in SOURCE_RATIOS}

	rng = random.Random(seed)
	reservoir: List[dict] = []

	train_path = out_dir / "train_raw.jsonl"
	val_path = out_dir / "val_raw.jsonl"
	tok_txt_path = out_dir / "tokenizer_train.txt"

	tok_budget = int(tok_sample_mb * 1024 * 1024)
	tok_bytes = 0
	train_count = 0
	val_count = 0

	def emit_doc(doc: dict, f_train, f_val, f_tok) -> None:
		nonlocal tok_bytes, train_count, val_count
		line = json.dumps(doc, ensure_ascii=False) + "\n"
		if _is_val_doc(doc["text"]):
			f_val.write(line)
			val_count += 1
		else:
			f_train.write(line)
			train_count += 1
			if tok_bytes < tok_budget:
				clean_text = doc["text"].replace("\r\n", "\n")
				f_tok.write(clean_text + "\n")
				tok_bytes += len(clean_text.encode("utf-8"))

	pbar = tqdm(total=total_bytes, unit="B", unit_scale=True, desc="Streaming corpus")
	with (
		train_path.open("w", encoding="utf-8") as f_train,
		val_path.open("w", encoding="utf-8") as f_val,
		tok_txt_path.open("w", encoding="utf-8") as f_tok,
	):
		while True:
			active = [
				name
				for name in SOURCE_RATIOS
				if not exhausted[name] and collected[name] < targets[name]
			]
			if not active:
				break

			# pull from whichever source is furthest behind its target progress ratio
			next_src = min(active, key=lambda n: collected[n] / max(targets[n], 1))
			try:
				text = next(streams[next_src])
			except StopIteration:
				exhausted[next_src] = True
				continue

			nbytes = len(text.encode("utf-8"))
			collected[next_src] += nbytes
			pbar.update(nbytes)

			doc = {"source": next_src, "text": text}
			if len(reservoir) < shuffle_buffer:
				reservoir.append(doc)
			else:
				idx = rng.randrange(len(reservoir))
				evicted = reservoir[idx]
				reservoir[idx] = doc
				emit_doc(evicted, f_train, f_val, f_tok)

		rng.shuffle(reservoir)
		for doc in reservoir:
			emit_doc(doc, f_train, f_val, f_tok)

	pbar.close()

	summary = {
		"total_mb_requested": total_mb,
		"source_mb": {k: round(v / (1024 * 1024), 2) for k, v in collected.items()},
		"train_docs": train_count,
		"val_docs": val_count,
		"tokenizer_sample_mb": round(tok_bytes / (1024 * 1024), 2),
	}
	(out_dir / "corpus_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
	print("\nCorpus preparation complete:")
	print(json.dumps(summary, indent=2))

def main() -> None:
	parser = argparse.ArgumentParser(description="Prepare balanced JP-EN pre-training corpus.")
	parser.add_argument("--preset", choices=list(PRESET_TOTAL_MB.keys()), default="dev")
	parser.add_argument("--total-mb", type=float, default=None, help="Override preset MB budget.")
	parser.add_argument("--tok-sample-mb", type=float, default=150.0)
	parser.add_argument("--out-dir", type=Path, default=None)
	parser.add_argument("--seed", type=int, default=42)
	args = parser.parse_args()

	total_mb = args.total_mb if args.total_mb is not None else PRESET_TOTAL_MB[args.preset]
	out_dir = args.out_dir if args.out_dir is not None else Path("data") / args.preset
	build_corpus(out_dir=out_dir, total_mb=total_mb, tok_sample_mb=args.tok_sample_mb, seed=args.seed)

if __name__ == "__main__":
	main()