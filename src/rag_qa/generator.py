from __future__ import annotations

import re
from typing import Any

from .models import RetrievedChunk
from .retrieval import tokenize
from .security import build_grounding_rules


SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?])\s+|\n+")


class GroundedGenerator:
    def answer(self, question: str, retrieved: list[RetrievedChunk], temperature: float = 0.2) -> tuple[str, list[dict[str, Any]], bool]:
        if not retrieved:
            return (
                "I do not have enough retrieved evidence to answer this question from the current knowledge base.",
                [],
                True,
            )

        evidence = _select_sentences(question, retrieved)
        if not evidence:
            return (
                "I do not have enough retrieved evidence to answer this question from the current knowledge base.",
                [],
                True,
            )

        bullets: list[str] = []
        citations: list[dict[str, Any]] = []
        seen = set()
        for item in evidence[:4]:
            label = f"[{item['rank']}]"
            sentence = item["sentence"].strip()
            if sentence and sentence not in seen:
                bullets.append(f"{sentence} {label}")
                seen.add(sentence)
            citations.append(
                {
                    "id": label,
                    "title": item["title"],
                    "section": item["section"],
                    "source": item["source"],
                    "chunk_id": item["chunk_id"],
                    "score": item["score"],
                }
            )

        preface = "Based on the retrieved internal knowledge base:"
        if _looks_chinese(question):
            preface = "根据检索到的内部知识库内容："
        answer = preface + "\n" + "\n".join(f"- {bullet}" for bullet in bullets)
        return answer, _dedupe_citations(citations), False


def make_prompt_preview(question: str, retrieved: list[RetrievedChunk]) -> str:
    context = "\n\n".join(
        f"[{result.rank}] {result.chunk.title} / {result.chunk.section}\n{result.chunk.text}"
        for result in retrieved
    )
    return f"{build_grounding_rules()}\n\nQuestion: {question}\n\nContext:\n{context}"


def _select_sentences(question: str, retrieved: list[RetrievedChunk]) -> list[dict[str, Any]]:
    q_terms = set(tokenize(_normalize_query(question)))
    selected: list[dict[str, Any]] = []
    for result in retrieved:
        sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(result.chunk.text) if s.strip()]
        sentence_scores: list[tuple[float, str]] = []
        for sentence in sentences:
            terms = set(tokenize(sentence))
            lexical = len(q_terms.intersection(terms)) / max(1, len(q_terms))
            sentence_scores.append((lexical + result.score, sentence))
        sentence_scores.sort(key=lambda item: item[0], reverse=True)
        for score, sentence in sentence_scores[:2]:
            if score <= 0:
                continue
            selected.append(
                {
                    "sentence": sentence,
                    "rank": result.rank,
                    "title": result.chunk.title,
                    "section": result.chunk.section,
                    "source": result.chunk.source,
                    "chunk_id": result.chunk.chunk_id,
                    "score": result.score,
                }
            )
    selected.sort(key=lambda item: (item["score"], len(item["sentence"])), reverse=True)
    return selected


def _tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text.lower())


def _normalize_query(question: str) -> str:
    expansions = {
        "return": "return returns response contains",
        "logs": "logs logging audit records storage",
        "handled": "handled handling redact redacted",
        "架构": "架构 pipeline stages 步骤",
    }
    normalized = question
    lowered = question.lower()
    for key, value in expansions.items():
        if key in lowered:
            normalized += " " + value
    return normalized


def _looks_chinese(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def _dedupe_citations(citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for citation in citations:
        key = citation["chunk_id"]
        if key not in seen:
            seen.add(key)
            unique.append(citation)
    return unique
