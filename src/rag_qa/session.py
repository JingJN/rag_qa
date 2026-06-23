from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import re
from typing import Deque

from .models import Turn
from .retrieval import tokenize


FOLLOW_UP_RE = re.compile(
    r"\b(it|its|that|this|they|them|those|these|same|previous|above|more)\b"
    r"|\b(what|how) about\b"
    r"|\bhow (many|much|long)\b",
    re.I,
)
CHINESE_FOLLOW_UP_RE = re.compile(r"(它|他们|她们|这个|那个|这些|那些|刚才|上面|前面|继续|更多|多少|多久|几天)")
GENERIC_FOLLOW_UP_TERMS = {"more", "details", "detail", "continue", "elaborate", "summary", "summarize"}


@dataclass
class SessionStore:
    max_turns: int = 4

    def __post_init__(self) -> None:
        self._sessions: dict[str, Deque[Turn]] = defaultdict(lambda: deque(maxlen=self.max_turns))

    def rewrite_query(self, session_id: str, question: str) -> str:
        history = list(self._sessions[session_id])
        related_history = _related_history(question, history)
        if not related_history:
            return question
        context_bits = [turn.question for turn in related_history]
        return "\n".join(context_bits + [question])

    def add_turn(self, session_id: str, question: str, answer: str) -> None:
        self._sessions[session_id].append(Turn(question=question, answer=answer))

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


def _related_history(question: str, history: list[Turn]) -> list[Turn]:
    if not history:
        return []
    if not (FOLLOW_UP_RE.search(question) or CHINESE_FOLLOW_UP_RE.search(question)):
        return []

    question_terms = set(tokenize(question))
    if not question_terms or question_terms.issubset(GENERIC_FOLLOW_UP_TERMS):
        return history[-1:]

    related = [
        turn
        for turn in history[-2:]
        if question_terms.intersection(tokenize(f"{turn.question} {turn.answer}"))
    ]
    return related or history[-1:]
