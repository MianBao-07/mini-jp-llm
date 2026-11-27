"""Diagnostic suite for comparing Japanese-English tokenizers.

Measures:
1. Lossless round-trip fidelity (decode(encode(s)) == s)
2. Cross-lingual fertility (tokens/char for JP vs. EN, arXiv:2305.15425)
3. UTF-8 byte-split rate (tokens decoding to replacement char U+FFFD)
4. Boundary consistency across Japanese psych-predicate contexts (arXiv:2505.19599)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from src.tokenizer.train_tokenizers import UnifiedTokenizer, load_tokenizer

EN_PROBES: List[str] = [
	"I am very sad today because it is raining.",
	"My friend seems happy about passing the Japanese exams.",
	"Can you explain the difference between wa and ga in simple terms?",
	"She is afraid of speaking Japanese with strangers.",
]

JP_PROBES: List[str] = [
	"今日は雨が降っているので、私はとても悲しいです。",
    "友達は日本語の試験に合格して嬉しがっている。",
    "「は」と「が」の違いを分かりやすく説明してください。",
    "彼女は見知らぬ人と日本語で話すのを怖がっている。",
]

# (target_predicate, sentences varying only subject/particle before target)
PSYCH_CONTEXT_GROUPS: List[Tuple[str, List[str]]] = [
 	("悲しい。", ["私は悲しい。", "彼は悲しい。", "友達が悲しい。", "妹も悲しい。"]),
    ("嬉しい。", ["私は嬉しい。", "先生は嬉しい。", "母が嬉しい。", "皆も嬉しい。"]),
    ("寂しがっている。", ["私は寂しがっている。", "犬は寂しがっている。", "弟が寂しがっている。"]),
    ("怖かった。", ["私は怖かった。", "子供は怖かった。", "猫が怖かった。"]),
]

@dataclass
class DiagnosticReport:
	name: str
	vocab_size: int
	roundtrip_pass_rate: float
	jp_tokens_per_char: float
	en_tokens_per_char: float
	jp_en_fertility_ratio: float
	byte_split_rate: float
	predicate_consistency_rate: float

def check_roundtrip(tok: UnifiedTokenizer, texts: Sequence[str]) -> float:
	passed = sum(1 for t in texts if tok.decode(tok.encode(t)) == t)
	return passed / max(len(texts), 1)

def compute_fertility(tok: UnifiedTokenizer, texts: Sequence[str]) -> float:
	total_tokens = sum(len(tok.encode(t)) for t in texts)
	total_chars = sum(len(t) for t in texts)
	return total_tokens / max(total_chars, 1)

def compute_byte_split_rate(tok: UnifiedTokenizer, texts: Sequence[str]) -> float:
	total_tokens = 0
	split_tokens = 0
	for text in texts:
		for tid in tok.encode(text):
			total_tokens += 1
			if "\ufffd" in tok.token_to_str(tid):
				split_tokens += 1
	return split_tokens / max(total_tokens, 1)

def compute_predicate_consistency(tok: UnifiedTokenizer) -> Tuple[float, List[str]]:
	"""measures how often a target predicate keeps identical token IDs across contexts"""
	consistent_groups = 0
	details: List[str] = []

	for target, sentences in PSYCH_CONTEXT_GROUPS:
		target_ids = tuple(tok.encode(target))
		suffix_patterns = set()
		per_sentence: List[str] = []

		for sent in sentences:
			prefix = sent[: -len(target)]
			prefix_ids = tok.encode(prefix)
			full_ids = tok.encode(sent)

			#if prefix tokenized cleanly without merge into target, slice
			if full_ids[: len(prefix_ids)] == prefix_ids:
				tail = tuple(full_ids[len(prefix_ids) :])
			else:
				tail = tuple(full_ids[-len(prefix_ids) :])

			suffix_patterns.add(tail)
			per_sentence.append(f"{sent} -> {tok.encode_readable_pieces(sent)}")

		is_consistent = len(suffix_patterns) == 1 and next(iter(suffix_patterns)) == target_ids
		if is_consistent:
			consistent_groups += 1

		status = "CONSISTENT" if is_consistent else "SPLIT/SHIFTED"
		details.append(f"  [{status}] target={target!r} | standalone={tok.encode_readable_pieces(target)}")
		details.extend(f"    {line}" for line in per_sentence)

	return consistent_groups / max(len(PSYCH_CONTEXT_GROUPS), 1), details

def evaluate_tokenizer(name: str, tok: UnifiedTokenizer, verbose: bool = True) -> DiagnosticReport:
    all_texts = EN_PROBES + JP_PROBES + [s for _, g in PSYCH_CONTEXT_GROUPS for s in g]
    rt_rate = check_roundtrip(tok, all_texts)
    jp_tpc = compute_fertility(tok, JP_PROBES)
    en_tpc = compute_fertility(tok, EN_PROBES)
    byte_split = compute_byte_split_rate(tok, JP_PROBES)
    consistency, details = compute_predicate_consistency(tok)

    if verbose:
        print(f"\n=== Tokenizer: {name} (kind={tok.kind}, vocab={tok.vocab_size}) ===")
        print(f"  Round-trip fidelity     : {rt_rate:.1%}")
        print(f"  JP fertility (tok/char) : {jp_tpc:.3f}")
        print(f"  EN fertility (tok/char) : {en_tpc:.3f}")
        print(f"  JP/EN fertility ratio   : {jp_tpc / max(en_tpc, 1e-9):.2f}x")
        print(f"  UTF-8 byte-split rate   : {byte_split:.1%}")
        print(f"  Predicate consistency   : {consistency:.1%}")
        for line in details:
            print(line)

    return DiagnosticReport(
        name=name,
        vocab_size=tok.vocab_size,
        roundtrip_pass_rate=rt_rate,
        jp_tokens_per_char=jp_tpc,
        en_tokens_per_char=en_tpc,
        jp_en_fertility_ratio=jp_tpc / max(en_tpc, 1e-9),
        byte_split_rate=byte_split,
        predicate_consistency_rate=consistency,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run diagnostics on trained tokenizers.")
    parser.add_argument("--dirs", nargs="+", type=Path, required=True)
    args = parser.parse_args()

    reports: Dict[str, DiagnosticReport] = {}
    for d in args.dirs:
        tok = load_tokenizer(d)
        reports[d.name] = evaluate_tokenizer(d.name, tok, verbose=True)

    print("\n=== Summary ===")
    print(f"{'Name':<15} {'RoundTrip':>10} {'JP tok/ch':>10} {'ByteSplit':>10} {'PredConsist':>12}")
    for r in reports.values():
        print(
            f"{r.name:<15} {r.roundtrip_pass_rate:>9.1%} {r.jp_tokens_per_char:>10.3f} "
            f"{r.byte_split_rate:>9.1%} {r.predicate_consistency_rate:>11.1%}"
        )


if __name__ == "__main__":
    main()