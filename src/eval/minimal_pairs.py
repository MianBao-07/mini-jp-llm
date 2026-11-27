from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F

from src.model.config import ModelConfig
from src.model.transformer import MiniLLM
from src.tokenizer.train_tokenizers import UnifiedTokenizer, load_tokenizer

# Confound-free 2x2 Japanese psych-predicate minimal pairs: (grammatical, ungrammatical)
# Every pair keeps the exact same predicate and swaps ONLY 1st-person <-> 3rd-person.
PSYCH_MINIMAL_PAIRS: List[Tuple[str, str]] = [
    ("私は悲しい。", "彼は悲しい。"),
    ("彼は悲しがっている。", "私は悲しがっている。"),
    ("私は嬉しい。", "友達は嬉しい。"),
    ("友達は嬉しがっている。", "私は嬉しがっている。"),
    ("私は寂しい。", "妹は寂しい。"),
    ("妹は寂しがっている。", "私は寂しがっている。"),
    ("私は怖い。", "彼女は怖い。"),
    ("彼女は怖がっている。", "私は怖がっている。"),
    ("私は水が欲しい。", "彼は水が欲しい。"),
    ("彼は水を欲しがっている。", "私は水を欲しがっている。"),
    ("私は頭が痛い。", "弟は頭が痛い。"),
    ("弟は頭を痛がっている。", "私は頭を痛がっている。"),
]


@dataclass
class SentenceScore:
	nll: float
	num_tokens: int
	ppl: float
	bpb: float

@torch.no_grad()
def score_sentence(
	model: MiniLLM,
	tok: UnifiedTokenizer,
	text: str,
	device: torch.device,
) -> SentenceScorel:
	"""Compute total NLL, per-token PPL, and tokenizer-invariant BPB for one sentence."""
	ids = [tok.eos_id] + tok.encode(text)
	if len(ids) < 2:
		raise ValueError(f"Encoded sentence too short: {text!r}")

	seq = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
	x, y = seq[:, :-1], seq[:, 1:]

	logits, _, _ = model(x)
	total_nll = F.cross_entropy(
		logits.reshape(-1, model.cfg.vocab_size),
		y.reshape(-1),
		reduction="sum",
	).item()

	num_tokens = y.numel()
	num_bytes = max(len(text.encode("utf-8")), 1)
	ppl = math.exp(min(total_nll / num_tokens, 50.0))
	bpb = total_nll / (num_bytes * math.log(2.0))
	return SentenceScore(nll=total_nll, num_tokens=num_tokens, ppl=ppl, bpb=bpb)


def load_pairs_from_jsonl(path: Path) -> List[Tuple[str, str]]:
	pairs: List[Tuple[str, str]] = []
	with path.open("r", encoding="utf-8") as f:
		for line in f:
			row = json.loads(line)
			good = row.get("good_sentence") or row.get("sentence_good")
			bad = row.get("bad_sentence") or row.get("sentence_bad")
			if good and bad:
				pairs.append((good, bad))
	return pairs

def evaluate_pairs(
	model: MiniLLM,
	tok: UnifiedTokenizer,
	pairs: List[Tuple[str, str]],
	device: torch.device,
	verbose: bool = True,
) -> dict:
	model.eval()
	ppl_correct = 0
	nll_correct = 0
	good_bpbs: List[float] = []

	for good, bad in pairs:
		sg = score_sentence(model, tok, good, device)
		sb = score_sentence(model, tok, bad, device)
		ppl_ok = sg.ppl < sb.ppl
		nll_ok = sg.nll < sb.nll
		ppl_correct += int(ppl_ok)
		nll_correct += int(nll_ok)
		good_bpbs.append(sg.bpb)

		if verbose:
			mark = "OK" if ppl_ok else "XX"
			print(
				f" [{mark}] good_ppl={sg.ppl:7.1f} (T={sg.num_tokens:2d}) vs "
				f"bad_ppl={sb.ppl:7.1f} (T={sb.num_tokens:2d}) | {good} vs {bad}"
			)

	n = max(len(pairs), 1)
	summary = {
		"num_pairs": len(pairs),
		"ppl_accuracy": round(ppl_correct / n, 4),
		"nll_accuracy": round(nll_correct / n, 4),
		"mean_good_bpb": round(sum(good_bpbs) / n, 4),
	}
	return summary

def main() -> None:
	parser = argparse.ArgumentParser(description="eval minillm on min pairs")
	parser.add_argument("--ckpt", type=Path, required=True, help="path to ckpt_best.pt / ckpt_latest.pt")
	parser.add_argument("--tokenizer-dir", type=Path, required=True)
	parser.add_argument("--jsonl", type=Path, default=None, help="optional jblimp jsonl file")
	parser.add_argument("--quiet", action="store_true")
	args = parser.parse_args()

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
	model_cfg = ModelConfig(**ckpt["model_cfg"])
	model = MiniLLM(model_cfg).to(device)
	model.load_state_dict(ckpt["model_state"])

	tok = load_tokenizer(args.tokenizer_dir)
	pairs = load_pairs_from_jsonl(args.jsonl) if args.jsonl else PSYCH_MINIMAL_PAIRS

	print(f"Loaded step={ckpt['step']} | tokens_seen={ckpt['tokens_seen']:,} | tokenizer={tok.kind}")
	summary = evaluate_pairs(model, tok, pairs, device, verbose=not args.quiet)
	print("\nSummary:", json.dumps(summary, indent=2))

if __name__ == "__main__":
	main()