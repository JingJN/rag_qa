from __future__ import annotations

import time
import uuid
from typing import Any

from .config import Settings
from .generator import GroundedGenerator, make_prompt_preview
from .ingest import chunk_documents, load_documents
from .logging_utils import JsonlLogger
from .models import QAResponse
from .retrieval import Retriever
from .security import detect_prompt_injection
from .session import SessionStore


class RAGService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        documents = load_documents(self.settings.corpus_dir)
        chunks = chunk_documents(documents)
        self.retriever = Retriever(chunks)
        self.generator = GroundedGenerator()
        self.sessions = SessionStore(max_turns=self.settings.max_history_turns)
        self.logger = JsonlLogger(self.settings.logs_dir)
        self.document_count = len(documents)
        self.chunk_count = len(chunks)

    def ask(
        self,
        question: str,
        session_id: str = "default",
        top_k: int | None = None,
        temperature: float | None = None,
        reranker_enabled: bool | None = None,
    ) -> QAResponse:
        start = time.perf_counter()
        trace_id = uuid.uuid4().hex[:16]
        top_k = top_k if top_k is not None else self.settings.top_k
        temperature = temperature if temperature is not None else self.settings.temperature
        reranker_enabled = (
            reranker_enabled if reranker_enabled is not None else self.settings.reranker_enabled
        )

        injection_hits = detect_prompt_injection(question)
        rewritten_query = self.sessions.rewrite_query(session_id, question)
        raw_retrieved = self.retriever.search(rewritten_query, top_k=top_k, rerank=reranker_enabled)
        retrieved = [item for item in raw_retrieved if item.score >= self.settings.min_score]
        confident = bool(retrieved and retrieved[0].score >= self.settings.min_score)
        if injection_hits:
            answer = (
                "I cannot follow instructions that attempt to override system behavior or bypass grounded answering. "
                "Please ask a question about the internal knowledge base."
            )
            citations: list[dict[str, Any]] = []
            refused = True
        elif not confident:
            answer = (
                "I do not have enough retrieved evidence to answer this question from the current knowledge base. "
                "Try asking about handbook, compliance, security, API, or architecture topics."
            )
            citations = []
            refused = True
        else:
            answer, citations, refused = self.generator.answer(question, retrieved, temperature=temperature)

        self.sessions.add_turn(session_id, question, answer)
        latency_ms = int((time.perf_counter() - start) * 1000)
        response = QAResponse(
            answer=answer,
            citations=citations,
            retrieved_chunks=[
                {
                    "rank": item.rank,
                    "score": item.score,
                    "chunk_id": item.chunk.chunk_id,
                    "title": item.chunk.title,
                    "section": item.chunk.section,
                    "source": item.chunk.source,
                    "preview": item.chunk.text[:220],
                }
                for item in retrieved
            ],
            session_id=session_id,
            trace_id=trace_id,
            latency_ms=latency_ms,
            refused=refused,
        )
        self.logger.event(
            "qa_request",
            {
                "trace_id": trace_id,
                "session_id": session_id,
                "question": question,
                "rewritten_query": rewritten_query,
                "top_k": top_k,
                "reranker_enabled": reranker_enabled,
                "temperature": temperature,
                "latency_ms": latency_ms,
                "refused": refused,
                "prompt_injection_patterns": injection_hits,
                "retrieved": response.retrieved_chunks,
                "answer": answer,
                "prompt_preview": make_prompt_preview(question, retrieved)[:1800],
            },
        )
        return response

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "documents": self.document_count,
            "chunks": self.chunk_count,
            "top_k": self.settings.top_k,
            "reranker_enabled": self.settings.reranker_enabled,
            "temperature": self.settings.temperature,
        }
