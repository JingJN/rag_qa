# Architecture Notes / 架构说明

## RAG pipeline

The RAG service has five main stages: ingestion, chunking, retrieval, reranking, and grounded generation. Ingestion loads supported internal documents and preserves source metadata. Chunking splits documents into bounded text windows with section titles. Retrieval scores chunks against the user query. Reranking applies phrase and section boosts. Grounded generation builds the final answer only from retrieved context and attaches citations.

RAG 服务包含五个主要阶段：文档导入、文本切分、检索、重排序和基于上下文的生成。导入阶段保留来源元数据；切分阶段按章节生成有限长度的 chunk；检索阶段根据用户问题打分；重排序阶段加入短语命中和章节命中奖励；生成阶段只依据检索上下文回答，并附带引用。

## Multi-turn dialogue

The session store keeps recent turns by session_id. For follow-up questions, the service rewrites retrieval input with only the related previous topic and the current question. Standalone new topics use the current question directly so unrelated history does not pollute retrieval.

## Scanned PDF handling

The demo repository uses Markdown documents for deterministic local execution. For scanned PDFs, the production ingestion path should run OCR first, store page-level text with page metadata, then pass the extracted text through the same chunking and indexing pipeline.
