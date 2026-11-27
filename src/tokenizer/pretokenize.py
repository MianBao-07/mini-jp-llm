from __future__ import annotations
import re
from typing import List
import fugashi
from tokenizers import NormalizedString, PreTokenizedString

# matches with either whitepsace (\s+) OR non-whitespace (\S+)
_WS_SPLIT_RE = re.compile(r"\s+|\S+")

class HybridMecabPreTokenizer:
	"""splits japanese texts using mecab morphemes while preserve English & whitespace losslessly"""

	def __init__(self) -> None:
		self._tagger = fugashi.Tagger()

	def split_text(self, text: str) -> List[str]:
		"""returns contiguous substrings whose concatenation equals 'text'"""
		raw_chunks: List[str] = []

		for match in _WS_SPLIT_RE.finditer(text):
			segment = match.group(0)
			if segment.isspace():
				raw_chunks.append(segment)
				continue

			# walks a cursor along 'segment' so no character is missed
			pos = 0
			for word in self._tagger(segment):
				surface = word.surface
				idx = segment.find(surface, pos)
				if idx == -1:
					raw_chunks.append(segment[pos:])
					pos = len(segment)
					break
				if idx > pos:
					raw_chunks.append(segment[pos:idx])
				raw_chunks.append(surface)
				pos = idx + len(surface)

			if pos < len(segment):
				raw_chunks.append(segment[pos:])


		chunks: List[str] = []
		i = 0
		while i < len(raw_chunks):
			cur = raw_chunks[i]
			if (
				cur.endswith(" ")
				and cur.isspace()
				and i+1 < len(raw_chunks)
				and raw_chunks[i+1].isascii()
				and raw_chunks[i+1][0].isalnum()
			):

				if len(cur) > 1:
					chunks.append(cur[:-1])
				chunks.append(" " + raw_chunks[i+1])
				i += 2
			else:
				chunks.append(cur)
				i += 1

		return chunks

	def _split_normalized(
		self, _index: int, normalized: NormalizedString
	) -> List[NormalizedString]:
		text = str(normalized)
		chunks = self.split_text(text)
		if not chunks:
			return [normalized]

		slices: List[NormalizedString] = []
		cursor = 0
		for chunk in chunks:
			end = cursor + len(chunk)
			slices.append(normalized.slice((cursor, end)))
			cursor = end
		return slices

	def pre_tokenize(self, pretok: PreTokenizedString) -> None:
		pretok.split(self._split_normalized)


