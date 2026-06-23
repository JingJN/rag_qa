from __future__ import annotations

from collections import Counter, defaultdict
import math
import re

from .models import Chunk, RetrievedChunk


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "be",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "me",
    "of",
    "or",
    "should",
    "tell",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "who",
    "why",
}


class Retriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.chunk_terms = [Counter(tokenize(chunk.text + " " + chunk.section)) for chunk in chunks]
        self.doc_freq: Counter[str] = Counter()
        for terms in self.chunk_terms:
            self.doc_freq.update(terms.keys())
        self.total_docs = max(1, len(chunks))
        self.idf = {
            term: math.log((self.total_docs + 1) / (df + 0.5)) + 1.0
            for term, df in self.doc_freq.items()
        }
        self.vectors = [self._tfidf(terms) for terms in self.chunk_terms]
        self.norms = [math.sqrt(sum(value * value for value in vector.values())) or 1.0 for vector in self.vectors]

    def search(self, query: str, top_k: int = 4, rerank: bool = True) -> list[RetrievedChunk]:
        query_terms = Counter(tokenize(query))
        if not query_terms:
            return []
        query_vector = self._tfidf(query_terms)
        query_norm = math.sqrt(sum(value * value for value in query_vector.values())) or 1.0

        scored: list[tuple[float, Chunk]] = []
        for chunk, vector, norm in zip(self.chunks, self.vectors, self.norms):
            overlap = set(query_vector).intersection(vector)
            if not overlap:
                continue
            score = sum(query_vector[t] * vector[t] for t in overlap) / (query_norm * norm)
            if rerank:
                score += 0.04 * _phrase_bonus(query, chunk.text)
                score += 0.03 * _section_bonus(query, chunk.section)
            scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievedChunk(chunk=chunk, score=round(score, 4), rank=index + 1)
            for index, (score, chunk) in enumerate(scored[:top_k])
        ]

    def _tfidf(self, terms: Counter[str]) -> dict[str, float]:
        weighted: dict[str, float] = {}
        length = sum(terms.values()) or 1
        for term, count in terms.items():
            weighted[term] = (count / length) * self.idf.get(term, 1.0)
        return weighted


def tokenize(text: str) -> list[str]:
    raw_tokens = [token.lower() for token in TOKEN_RE.findall(text)]
    tokens: list[str] = []
    for token in raw_tokens:
        if token in STOPWORDS:
            continue
        tokens.append(token)
        if re.fullmatch(r"[A-Za-z0-9_]{5,}", token):
            tokens.extend(_word_ngrams(token))
    return tokens


def _word_ngrams(token: str) -> list[str]:
    return [token[index : index + 4] for index in range(0, max(0, len(token) - 3))]


def _phrase_bonus(query: str, text: str) -> float:
    query_terms = [t for t in tokenize(query) if len(t) > 1]
    if not query_terms:
        return 0.0
    lowered = text.lower()
    hits = sum(1 for term in query_terms if term in lowered)
    return hits / len(query_terms)


def _section_bonus(query: str, section: str) -> float:
    query_set = set(tokenize(query))
    section_set = set(tokenize(section))
    if not query_set or not section_set:
        return 0.0
    return len(query_set.intersection(section_set)) / len(query_set)


def context_precision(results: list[RetrievedChunk], expected_terms: list[str]) -> float:
    if not results:
        return 0.0
    expected = set(tokenize(" ".join(expected_terms)))
    if not expected:
        return 0.0
    relevant = 0
    for result in results:
        terms = set(tokenize(result.chunk.text + " " + result.chunk.section))
        if terms.intersection(expected):
            relevant += 1
    return relevant / len(results)


def aggregate_terms(chunks: list[Chunk]) -> dict[str, int]:
    counts: defaultdict[str, int] = defaultdict(int)
    for chunk in chunks:
        for token in set(tokenize(chunk.text)):
            counts[token] += 1
    return dict(counts)
