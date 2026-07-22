from __future__ import annotations

from array import array
from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence


LabelCodeArray = array
OffsetArray = array
LengthArray = array


@dataclass(frozen=True)
class LightToken:
    _doc: 'LightDoc'
    _index: int

    @property
    def text(self) -> str:
        start = self._doc._token_starts[self._index]
        length = self._doc._token_lengths[self._index]
        return self._doc.text[start:start + length]

    @property
    def pos_(self) -> str:
        return self._doc._pos_vocab[self._doc._pos_codes[self._index]]

    @property
    def dep_(self) -> str:
        return self._doc._dep_vocab[self._doc._dep_codes[self._index]]

    @property
    def idx(self) -> int:
        return self._doc._token_starts[self._index]

    @property
    def has_vector(self) -> bool:
        return False

    def __len__(self) -> int:
        return self._doc._token_lengths[self._index]

    def __str__(self) -> str:
        return self.text


class LightDoc:
    __slots__ = (
        'text',
        '_token_starts',
        '_token_lengths',
        '_pos_vocab',
        '_pos_codes',
        '_dep_vocab',
        '_dep_codes',
        '_sent_ranges',
    )

    def __init__(
        self,
        text: str,
        token_starts: OffsetArray,
        token_lengths: LengthArray,
        pos_vocab: Sequence[str],
        pos_codes: LabelCodeArray,
        dep_vocab: Sequence[str],
        dep_codes: LabelCodeArray,
        sent_ranges: Sequence[tuple[int, int]],
    ) -> None:
        self.text = text
        self._token_starts = token_starts
        self._token_lengths = token_lengths
        self._pos_vocab = tuple(pos_vocab)
        self._pos_codes = pos_codes
        self._dep_vocab = tuple(dep_vocab)
        self._dep_codes = dep_codes
        self._sent_ranges = tuple((int(start), int(end)) for start, end in sent_ranges)

    @classmethod
    def from_spacy(cls, doc) -> 'LightDoc':
        token_starts = array('I')
        token_lengths = array('H')
        pos_labels = []
        dep_labels = []

        for token in doc:
            token_starts.append(int(token.idx))
            token_lengths.append(len(token.text))
            pos_labels.append(token.pos_ or '')
            dep_labels.append(token.dep_ or '')

        try:
            sent_ranges = [(int(sent.start), int(sent.end)) for sent in doc.sents]
        except ValueError:
            sent_ranges = []

        if len(doc) and not sent_ranges:
            sent_ranges = [(0, len(doc))]

        pos_vocab, pos_codes = _encode_labels(pos_labels)
        dep_vocab, dep_codes = _encode_labels(dep_labels)
        return cls(doc.text, token_starts, token_lengths, pos_vocab, pos_codes, dep_vocab, dep_codes, sent_ranges)

    def __iter__(self) -> Iterator[LightToken]:
        for index in range(len(self)):
            yield LightToken(self, index)

    def __len__(self) -> int:
        return len(self._token_starts)

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step != 1:
                raise ValueError('LightDoc slices do not support steps')
            return self._slice_tokens(start, stop)
        return LightToken(self, index)

    def __str__(self) -> str:
        return self.text

    @property
    def sents(self) -> Iterator['LightDoc']:
        for start, end in self._sent_ranges:
            sentence = self._slice_tokens(start, end)
            if sentence is not None:
                yield sentence

    def char_span(self, start_idx: int, end_idx: int, alignment_mode: str = 'strict'):
        if start_idx < 0 or end_idx < start_idx:
            return None
        if start_idx >= len(self.text):
            return None

        if alignment_mode not in {'strict', 'contract', 'expand'}:
            raise ValueError(f'unsupported alignment_mode: {alignment_mode}')

        if alignment_mode == 'expand':
            start_token = None
            end_token = None
            for index in range(len(self)):
                token_start = self._token_starts[index]
                token_end = token_start + self._token_lengths[index]
                if token_end > start_idx and start_token is None:
                    start_token = index
                if token_start < end_idx:
                    end_token = index + 1
            if start_token is None or end_token is None or start_token >= end_token:
                return None
            return self._slice_tokens(start_token, end_token)

        contained = []
        for index in range(len(self)):
            token_start = self._token_starts[index]
            token_end = token_start + self._token_lengths[index]
            if token_start >= start_idx and token_end <= end_idx:
                contained.append(index)

        if not contained:
            return None

        if alignment_mode == 'strict':
            first = contained[0]
            last = contained[-1]
            first_start = self._token_starts[first]
            last_end = self._token_starts[last] + self._token_lengths[last]
            if first_start != start_idx or last_end != end_idx:
                return None

        return self._slice_tokens(contained[0], contained[-1] + 1)

    def _slice_tokens(self, start_token: int, end_token: int):
        if start_token < 0 or end_token > len(self) or start_token >= end_token:
            return None

        text_start = self._token_starts[start_token]
        text_end = self._token_starts[end_token - 1] + self._token_lengths[end_token - 1]
        sliced_text = self.text[text_start:text_end]

        sliced_starts = array('I', (start - text_start for start in self._token_starts[start_token:end_token]))
        sliced_lengths = array('H', self._token_lengths[start_token:end_token])
        sliced_pos_codes = array('H', self._pos_codes[start_token:end_token])
        sliced_dep_codes = array('H', self._dep_codes[start_token:end_token])

        sent_ranges = []
        for sent_start, sent_end in self._sent_ranges:
            overlap_start = max(start_token, sent_start)
            overlap_end = min(end_token, sent_end)
            if overlap_start < overlap_end:
                sent_ranges.append((overlap_start - start_token, overlap_end - start_token))

        if not sent_ranges:
            sent_ranges = [(0, end_token - start_token)]

        return LightDoc(
            text=sliced_text,
            token_starts=sliced_starts,
            token_lengths=sliced_lengths,
            pos_vocab=self._pos_vocab,
            pos_codes=sliced_pos_codes,
            dep_vocab=self._dep_vocab,
            dep_codes=sliced_dep_codes,
            sent_ranges=sent_ranges,
        )


def _encode_labels(labels: Iterable[str]) -> tuple[tuple[str, ...], LabelCodeArray]:
    vocab = []
    label_to_code = {}
    codes = array('H')
    for label in labels:
        code = label_to_code.get(label)
        if code is None:
            code = len(vocab)
            label_to_code[label] = code
            vocab.append(label)
        codes.append(code)
    return tuple(vocab), codes
