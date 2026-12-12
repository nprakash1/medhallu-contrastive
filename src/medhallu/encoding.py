"""Turn (question, evidence, answer) into BERT inputs.

Layout: [CLS] question [SEP] evidence [SEP] answer [SEP]. The question and
answer are capped first; evidence gets the remaining budget. When evidence does
not fit, sentences are ranked by a rule that ignores the answer (see
``select_sentences``). The budget still depends on the answer's length, so when
evidence is cut, a longer answer can keep fewer sentences than its partner
(30 of 1,000 MedHallu test questions). Claims have no question, so that
segment is dropped when it is empty.
"""

from __future__ import annotations

import random
import re

from .data import Record

INPUT_MODES = ("full", "no_evidence", "shuffled_evidence", "answer_only", "evidence_only")

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by did do does for from had has have in is it its of on or "
    "that the their there these this to was were what when which who with whether than "
    "after before during between into over under not no can could may might will would".split()
)


def split_sentences(passages: tuple[str, ...] | list[str]) -> list[str]:
    return [s.strip() for p in passages for s in _SENTENCE_BOUNDARY.split(p) if s.strip()]


def content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 2 and w not in _STOPWORDS}


def select_sentences(question: str, sentences: list[str], lengths: list[int], budget: int) -> list[int]:
    """Indices of sentences to keep, in original order.

    Keep everything if it fits. Otherwise rank sentences by how many question
    content words they contain (earlier sentences win ties), add them greedily
    while they fit, then restore document order.
    """
    if sum(lengths) <= budget:
        return list(range(len(sentences)))
    q_words = content_words(question)
    ranked = sorted(range(len(sentences)), key=lambda i: (-len(q_words & content_words(sentences[i])), i))
    kept, used = [], 0
    for i in ranked:
        if used + lengths[i] <= budget:
            kept.append(i)
            used += lengths[i]
    return sorted(kept)


def shuffled_knowledge(records: list[Record], seed: int) -> dict[str, tuple[str, ...]]:
    """Give every record the evidence of a different record (a derangement)."""
    order = list(range(len(records)))
    random.Random(seed).shuffle(order)
    donors = {}
    for pos, idx in enumerate(order):
        donor = order[(pos + 1) % len(order)] if len(order) > 1 else idx
        donors[records[idx].record_id] = records[donor].knowledge
    return donors


class InputEncoder:
    def __init__(
        self,
        tokenizer,
        max_length: int = 512,
        max_question_tokens: int = 64,
        max_answer_tokens: int = 160,
        cache: dict[str, list[int]] | None = None,
    ):
        if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
            raise ValueError("Tokenizer must define CLS and SEP tokens.")
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_question_tokens = max_question_tokens
        self.max_answer_tokens = max_answer_tokens
        self.cache = {} if cache is None else cache

    def _ids(self, text: str) -> list[int]:
        ids = self.cache.get(text)
        if ids is None:
            ids = self.cache[text] = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return ids

    def encode_evidence(self, question: str, knowledge: tuple[str, ...], budget: int) -> list[int]:
        sentences = split_sentences(knowledge)
        sentence_ids = [self._ids(s) for s in sentences]
        keep = select_sentences(question, sentences, [len(ids) for ids in sentence_ids], max(budget, 0))
        return [tok for i in keep for tok in sentence_ids[i]]

    def encode(self, question: str, knowledge: tuple[str, ...], answer: str, mode: str) -> dict[str, list[int]]:
        if mode not in INPUT_MODES:
            raise ValueError(f"Unknown input mode {mode!r}; expected one of {INPUT_MODES}.")
        cls, sep = self.tokenizer.cls_token_id, self.tokenizer.sep_token_id

        if mode == "evidence_only":
            ids = [cls, *self.encode_evidence(question, knowledge, self.max_length - 2), sep]
            return {"input_ids": ids, "token_type_ids": [0] * len(ids)}

        answer_ids = self._ids(answer)[: self.max_answer_tokens]
        if mode == "answer_only":
            first = [cls]
        else:
            question_ids = self._ids(question)[: self.max_question_tokens]
            first = [cls, *question_ids, sep] if question_ids else [cls]
            if mode != "no_evidence":
                budget = self.max_length - len(first) - len(answer_ids) - 2
                first += self.encode_evidence(question, knowledge, budget) + [sep]

        second = answer_ids[: self.max_length - len(first) - 1] + [sep]
        input_ids = first + second
        return {"input_ids": input_ids, "token_type_ids": [0] * len(first) + [1] * len(second)}
