# Technical Specification

## Chat API

The chat API returns answer, citations, retrieved_chunks, session_id, trace_id, latency_ms, and refused.

The service exposes POST /chat for retrieval-augmented question answering. Request JSON contains session_id, question, optional top_k, optional reranker_enabled, and optional temperature. Response JSON contains answer, citations, retrieved_chunks, session_id, trace_id, latency_ms, and refused.

The answer field is a natural-language response grounded in retrieved context. Citations contain title, section, source, chunk_id, and score. retrieved_chunks are returned for debugging and evaluation, but callers should display citations rather than raw chunks in normal user interfaces.

## Latency objective

The system target is p90 latency under 10 seconds end-to-end for normal questions. Local lexical retrieval is expected to complete in milliseconds for the demo corpus. In a production LLM deployment, the primary latency budget is model generation, followed by OCR ingestion and optional reranking.

## Configuration

RAG_TOP_K controls the number of chunks placed into context. RAG_RERANKER enables lexical phrase and section boosting. RAG_TEMPERATURE controls generation variability for provider implementations that support it. RAG_MIN_SCORE controls refusal behavior when retrieval confidence is too low.
