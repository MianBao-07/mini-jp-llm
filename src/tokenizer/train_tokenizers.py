"""Train and load controlled Japanese-English tokenizers for ablation studies.

Supported backends:
1. byte_bpe   : Standard GPT-2/Llama Byte-Level BPE (no Japanese word boundaries)
2. mecab_bpe  : Lossless MeCab/UniDic pre-tokenization + Byte-Level BPE
3. sp_unigram : SentencePiece Unigram with byte fallback
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import sentencepiece as spm
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from src.tokenizer.pretokenize import HybridMecabPreTokenizer

SPECIAL_TOKENS: List[str] = [
	"<|endoftext|>",
	"<|pad|>",
	"<|system|>",
	"<|user|>",
	"<|assistant|>",
]

@dataclass
class UnifiedTokenizer:
	"""Common interference over HuggingFace `tokenizers` and `sentencepiece`"""

	kind: str
	_hf_tok: Tokenizer | None = None
	_sp_proc: spm.SentencePieceProcessor | None = None

	def encode(self, text: str) -> List[int]:
		if self._hf_tok is not None:
			return self._hf_tok.encode(text).ids
		assert self._sp_proc is not None
		return list(self._sp_proc.encode(text, out_type=int))

	def encode_readable_pieces(self, text: str) -> List[str]:
		"""Human-readable per-token strings (shows `\\ufffd` or `<0x...> on byte splits)"""
		ids = self.encode(text)
		if self._hf_tok is not None:
			return [self._hf_tok.decode([tid], skip_special_tokens=False) for tid in ids]
		assert self._sp_proc is not None
		pieces: List[str] = []
		for tid in ids:
			piece = self._sp_proc.id_to_piece(tid)
			if piece.startswith("<0x") and piece.endswith(">"):
				pieces.append(piece)
			else:
				pieces.append(piece.replace("\u2581", " "))
		return pieces

	def decode(self, ids: Sequence[int]) -> str:
		if self._hf_tok is not None:
			return self._hf_tok.decode(list(ids), skip_special_tokens=False)
		assert self._sp_proc is not None
		return self._sp_proc.decode(list(ids))

	def token_to_str(self, token_id: int) -> str:
		return self.decode([token_id])

	@property
	def vocab_size(self) -> int:
		if self._hf_tok is not None:
			return self._hf_tok.get_vocab_size()
		assert self._sp_proc is not None
		return self._sp_proc.get_piece_size()

	def special_token_id(self, token: str) -> int:
		if self._hf_tok is not None:
			tid = self._hf_tok.token_to_id(token)
			if tid is None:
				raise KeyError(f"Special toekn {token!r} not found in HF tokenizer.")
			return tid
		assert self._sp_proc is not None
		tid = self._sp_proc.piece_to_id(token)
		if tid == self._sp_proc.unk_id() and token != "<unk>":
			raise KeyError(f"Special token {token!r} not found in SentencePiece tokenizer.")
		return tid

	@property
	def eos_id(self) -> int:
		return self.special_token_id("<|endoftext|>")

	@property
	def pad_id(self) -> int:
		return self.special_token_id("<|pad|>")

def _build_hf_bpe(kind: str) -> Tokenizer:
	tok = Tokenizer(models.BPE())
	if kind == "byte_bpe":
		tok.pre_tokenizer = pre_tokenizers.ByteLevel(
			add_prefix_space=False, use_regex=True
		)
	elif kind == "mecab_bpe":
		tok.pre_tokenizer = pre_tokenizers.Sequence(
			[
				pre_tokenizers.PreTokenizer.custom(HybridMecabPreTokenizer()),
				pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
			]
		)
	else:
		raise ValueError(f"Unsupported HF BPE kind: {kind!r}")

	tok.decoder = decoders.ByteLevel()
	return tok

def train_tokenizer(
	kind: str,
	input_files: Iterable[Path],
	output_dir: Path,
	vocab_size: int = 32_000,
	min_frequency: int = 2,
) -> UnifiedTokenizer:
	"""Train one of {byte_bpe, mecab_bpe, sp_unigram} and save to `output_dir`"""
	output_dir.mkdir(parents=True, exist_ok=True)
	files_str = [str(Path(p)) for p in input_files]
	meta = {"kind": kind, "vocab_size":vocab_size, "special_tokens": SPECIAL_TOKENS}

	if kind in ("byte_bpe", "mecab_bpe"):
		tok = _build_hf_bpe(kind)
		trainer = trainers.BpeTrainer(
			vocab_size=vocab_size,
			min_frequency=min_frequency,
			special_tokens=SPECIAL_TOKENS,
			initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
		)
		tok.train(files=files_str, trainer=trainer)

		# custom python pre-tokenizers cant be serialized into tokenizer.json
		# strip before saving and reattach dynamically in load_tokenizer()
		if kind == "mecab_bpe":
			tok.pre_tokenizer = pre_tokenizers.ByteLevel(
				add_prefix_space=False, use_regex=False
			)
		tok.save(str(output_dir / "tokenizer.json"))
		(output_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
		return load_tokenizer(output_dir)

	if kind == "sp_unigram":
		model_prefix = str(output_dir / "spm")
		spm.SentencePieceTrainer.train(
			input=",".join(files_str),
			model_prefix=model_prefix,
			vocab_size=vocab_size,
			model_type="unigram",
			character_coverage=0.9995,
			byte_fallback=True,
			split_digits=True,
			add_dummy_prefix=False,
			remove_extra_whitespaces=False,
			normalization_rule_name="identity",
			max_sentence_length=8192,
			input_sentence_size=2_000_000,
			shuffle_input_sentence=True,
			unk_id=0,
			bos_id=-1,
			eos_id=-1,
			pad_id=-1,
			user_defined_symbols=",".join(SPECIAL_TOKENS),
		)
		(output_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
		return load_tokenizer(output_dir)

	raise ValueError(f"Unknown tokenizer kind: {kind!r}")

def load_tokenizer(model_dir: Path) -> UnifiedTokenizer:
	"""load a trained tokenizer directory with its original pre-tokenizer intact"""
	meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
	kind = meta["kind"]

	if kind in ("byte_bpe", "mecab_bpe"):
		tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
		if kind == "mecab_bpe":
			tok.pre_tokenizer = pre_tokenizers.Sequence(
				[
					pre_tokenizers.PreTokenizer.custom(HybridMecabPreTokenizer()),
					pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
				]
			)
		return UnifiedTokenizer(kind=kind, _hf_tok=tok)

	if kind == "sp_unigram":
		proc = spm.SentencePieceProcessor()
		proc.load(str(model_dir / "spm.model"))
		return UnifiedTokenizer(kind=kind, _sp_proc=proc)

	raise ValueError(f"Unknown tokenizer kind in meta.json: {kind!r}")

def main() -> None:
	parser = argparse.ArgumentParser(description="Train a JP-EN tokenizer")
	parser.add_argument("--kind", choices=["byte_bpe", "mecab_bpe", "sp_unigram"], required=True)
	parser.add_argument("--input", nargs="+", type=Path, required=True)
	parser.add_argument("--out", type=Path, required=True)
	parser.add_argument("--vocab-size", type=int, default=32_000)
	parser.add_argument("--min-freq", type=int, default=2)
	args = parser.parse_args()

	tok = train_tokenizer(
		kind=args.kind,
		input_files=args.input,
		output_dir=args.out,
		vocab_size=args.vocab_size,
		min_frequency=args.min_freq,
	)
	print(f"Trained {tok.kind} | vocab_size={tok.vocab_size} | eos_id={tok.eos_id} -> {args.out}")

if __name__ == "__main__":
	main()