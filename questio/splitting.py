from copy import copy

import nltk
from tqdm import tqdm


def tokenize(text):
    return [token.lower() for token in nltk.word_tokenize(text) if any(char.isalpha() for char in token)]


class Segmentation:

    SPLIT_POLICIES = ['by_endline', 'by_sentence']

    def __init__(self, split_policy='by_sentence', tokens_per_fragment=500, min_tokens=8, keep_full=True):
        assert split_policy in Segmentation.SPLIT_POLICIES, \
            f'unknown policy, valid ones are {Segmentation.SPLIT_POLICIES}'
        self.split_policy = split_policy
        self.tokens_per_fragment = tokens_per_fragment
        self.min_tokens = min_tokens
        self.keep_full = keep_full
        self.groups = None
        self.fragment_char_spans = None

    def fit(self, X, y):
        return self

    def transform(self, documents, authors, filenames, label_encode=False):
        fragments = copy(documents) if self.keep_full else []
        authors_fragments = copy(authors) if self.keep_full else []
        groups = list(filenames) if self.keep_full else []
        fragment_spans = [None] * len(fragments)

        for i, (document, group) in tqdm(
            enumerate(zip(documents, filenames)),
            total=len(documents),
            desc='generating fragments',
        ):
            if self.split_policy == 'by_endline':
                units = self._split_by_endline(document)
            elif self.split_policy == 'by_sentence':
                units = self._split_by_sentences(document)
            else:
                raise ValueError(f'unsupported split policy: {self.split_policy}')

            text_fragments, spans = self._windows(units, tokens_per_fragment=self.tokens_per_fragment)
            fragments.extend(text_fragments)
            fragment_spans.extend(spans)
            groups.extend([group] * len(text_fragments))
            if authors is not None:
                authors_fragments.extend([authors[i]] * len(text_fragments))

        self.groups = self.add_idx(groups)
        self.fragment_char_spans = {
            group: span for group, span in zip(self.groups, fragment_spans)
        }
        return fragments, authors_fragments

    def add_idx(self, filenames):
        count = {}
        groups_counted = []

        for name in filenames:
            if name in count:
                count[name] += 1
            else:
                count[name] = 0
            groups_counted.append(f"{name}_{count[name]}")
        return groups_counted

    def fit_transform(self, documents, authors, filenames):
        return self.fit(documents, authors).transform(documents, authors, filenames=filenames)

    def _split_by_endline(self, document):
        text = document.text if hasattr(document, 'text') else document
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        return [(line, len(tokenize(line)), None, None) for line in lines]

    def _split_by_sentences(self, document):
        if hasattr(document, '_sent_ranges') and hasattr(document, '_token_starts'):
            units = []
            for sent_start, sent_end in document._sent_ranges:
                if sent_start >= sent_end:
                    continue
                start_char = document._token_starts[sent_start]
                last_token = sent_end - 1
                end_char = document._token_starts[last_token] + document._token_lengths[last_token]
                sentence_text = document.text[start_char:end_char].strip()
                if not sentence_text:
                    continue

                token_count = 0
                for token_index in range(sent_start, sent_end):
                    token_start = document._token_starts[token_index]
                    token_length = document._token_lengths[token_index]
                    token_text = document.text[token_start:token_start + token_length]
                    if any(char.isalpha() for char in token_text):
                        token_count += 1
                units.append((sentence_text, token_count, start_char, end_char))
        else:
            text = document.text if hasattr(document, 'text') else document
            units = []
            for sentence_text in nltk.tokenize.sent_tokenize(text):
                sentence_text = sentence_text.strip()
                if not sentence_text:
                    continue
                units.append((sentence_text, len(tokenize(sentence_text)), None, None))

        return self._merge_short_units(units)

    def _merge_short_units(self, units):
        if not units:
            return []

        merged = list(units)
        i = 0
        while i < len(merged):
            text, token_count, start_char, end_char = merged[i]
            if token_count >= self.min_tokens or len(merged) == 1:
                i += 1
                continue

            if i < len(merged) - 1:
                next_text, next_count, next_start, next_end = merged[i + 1]
                merged[i + 1] = (
                    f'{text} {next_text}',
                    token_count + next_count,
                    start_char if start_char is not None else next_start,
                    next_end if next_end is not None else end_char,
                )
                merged.pop(i)
            else:
                prev_text, prev_count, prev_start, prev_end = merged[i - 1]
                merged[i - 1] = (
                    f'{prev_text} {text}',
                    prev_count + token_count,
                    prev_start,
                    end_char if end_char is not None else prev_end,
                )
                merged.pop(i)

        return merged

    def _windows(self, units, tokens_per_fragment):
        new_fragments = []
        fragment_spans = []
        current_texts = []
        current_count = 0
        current_start = None
        current_end = None

        for text, token_count, start_char, end_char in units:
            if token_count >= tokens_per_fragment:
                if current_texts:
                    new_fragments.append(' '.join(current_texts))
                    fragment_spans.append((current_start, current_end))
                    current_texts = []
                    current_count = 0
                    current_start = None
                    current_end = None
                new_fragments.append(text)
                fragment_spans.append((start_char, end_char) if start_char is not None else None)
                continue

            current_texts.append(text)
            current_count += token_count
            if current_start is None:
                current_start = start_char
            current_end = end_char if end_char is not None else current_end
            if current_count >= tokens_per_fragment:
                new_fragments.append(' '.join(current_texts))
                fragment_spans.append((current_start, current_end) if current_start is not None else None)
                current_texts = []
                current_count = 0
                current_start = None
                current_end = None

        if current_texts:
            new_fragments.append(' '.join(current_texts))
            fragment_spans.append((current_start, current_end) if current_start is not None else None)

        return new_fragments, fragment_spans
