# RAG + Generative AI QA Service

This repository is a runnable MVP for a bilingual internal-knowledge-base QA system. It supports grounded answers, citations, multi-turn session context, refusal on weak retrieval, prompt-injection checks, PII-redacted JSONL logs, evaluation, and cost sensitivity analysis.

The demo is intentionally dependency-light: it uses Python standard library only, so it can run locally without network access. The generation layer is extractive and grounded by default; the service boundary is structured so a production LLM provider can replace `GroundedGenerator` without changing ingestion, retrieval, logging, or evaluation.

## Run

Run all commands from the repository root:

```bash
cd /path/to/rag_qa
```

Start the API server in one terminal window:

```bash
PYTHONPATH=src python3 -m rag_qa.server --host 127.0.0.1 --port 8000
```

If port `8000` is already in use, check which process is listening on it:

```bash
lsof -nP -iTCP:8000 -sTCP:LISTEN
```

The output includes a `PID` column. If the process is the old local server want to stop, terminate it with:

```bash
kill <PID>
```

Keep this terminal open while using the service. The command starts a local web server and keeps running until you stop it with `Ctrl+C`.

Open a second terminal window for the `curl` commands below. The server must stay running in the first terminal.

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{"status": "ok"}
```

Ask a question from the second terminal:

```bash
curl -s http://127.0.0.1:8000/chat \
  -H 'content-type: application/json' \
  -d '{"session_id":"demo","question":"What does the chat API return?"}'
```

Chinese example:

```bash
curl -s http://127.0.0.1:8000/chat \
  -H 'content-type: application/json' \
  -d '{"session_id":"demo-cn","question":"员工年假政策是什么？"}'
```

Responses are grounded in the local files under `data/knowledge_base`. Request
logs are written as redacted JSONL files under `logs`.

## Multi-turn Dialogue

Multi-turn dialogue is supported through `session_id`. Use the same `session_id` for follow-up questions, and the service will reuse recent session context when the new question looks like a continuation of the previous topic.

Example first turn:

```bash
curl -s http://127.0.0.1:8000/chat \
  -H 'content-type: application/json' \
  -d '{"session_id":"leave-demo","question":"Tell me about annual leave."}'
```

Example follow-up turn:

```bash
curl -s http://127.0.0.1:8000/chat \
  -H 'content-type: application/json' \
  -d '{"session_id":"leave-demo","question":"How many days is it?"}'
```

The second question can rely on the first turn because both requests use `leave-demo`. If use a different `session_id`, the request starts a separate conversation. If ask a new standalone topic in the same session, the service uses the new question directly instead of forcing unrelated history into retrieval. Session history is stored in memory, so it is cleared when the server process restarts. By default the service keeps up to `4` turns per session, configured with `RAG_MAX_HISTORY_TURNS`.

## CLI

It can also use the service from an interactive command-line interface without starting the HTTP server:

```bash
PYTHONPATH=src python3 -m rag_qa.cli
```

The CLI prints `question>` and waits for input. Type a question and press Enter:

```text
question> What does the chat API return?
```

The response is printed as JSON with the same fields returned by the `/chat` API, including `answer`, `citations`, `retrieved_chunks`, `session_id`, `trace_id`, `latency_ms`, and `refused`.

To test multi-turn dialogue in the CLI, ask a follow-up question before exiting:

```text
question> Tell me about annual leave.
question> How many days is it?
```

The CLI uses a fixed `session_id` of `cli`, so follow-up questions in the same CLI session can reuse recent context. New standalone topics are still retrieved from the new question itself, so switching topics should not pull in unrelated answers from earlier CLI turns. Press Enter on an empty line to exit.

## Code Architecture

The main source code lives under `src/rag_qa`:

- `server.py`: HTTP server entry point. It exposes `GET /health` and `POST /chat`, parses request JSON, calls the service layer, and returns JSON responses.
- `cli.py`: interactive CLI entry point. It creates the same service used by the HTTP server and prints each response as JSON.
- `service.py`: application orchestration layer. It loads settings, documents, chunks, retrieval, generation, session memory, logging, refusal behavior, and the final `QAResponse`.
- `config.py`: environment-backed runtime settings such as corpus directory, logs directory, `top_k`, reranker flag, temperature, minimum retrieval score, and session history size.
- `ingest.py`: local corpus loader and Markdown/text chunker. It extracts titles and section headings, then creates chunks with source metadata.
- `retrieval.py`: dependency-free TF-IDF-style retrieval with English token normalization, Chinese character tokens, lightweight word n-grams, phrase boost, and section-title boost.
- `generator.py`: grounded extractive answer builder. It selects evidence sentences from retrieved chunks, adds citation markers, and refuses when there is not enough evidence.
- `session.py`: in-memory multi-turn session store. It keeps a bounded history
  per `session_id` and rewrites only follow-up-style retrieval queries with
  related previous topics.
- `security.py`: prompt-injection pattern detection and grounding rules used in prompt previews.
- `pii.py` and `logging_utils.py`: PII redaction and JSONL request logging.
- `models.py`: shared dataclasses for documents, chunks, retrieval results, turns, and API responses.
- `evaluate.py`: local evaluation runner that writes `evaluation_results.json`.
- `cost_analysis.py`: simple cost sensitivity analysis for different `top_k`, reranker, and temperature settings.

## API

`POST /chat`

Request:

```json
{
  "session_id": "demo",
  "question": "How should PII be handled in logs?",
  "top_k": 4,
  "reranker_enabled": true,
  "temperature": 0.2
}
```

Response fields:

- `answer`: grounded natural-language answer.
- `citations`: source title, section, file path, chunk id, and score.
- `retrieved_chunks`: filtered retrieval previews for debugging/evaluation.
- `session_id`, `trace_id`, `latency_ms`, `refused`.

## Configuration

Environment variables:

- `RAG_CORPUS_DIR`: corpus directory, default `data/knowledge_base`.
- `RAG_LOGS_DIR`: JSONL log directory, default `logs`.
- `RAG_TOP_K`: default retrieval count, default `4`.
- `RAG_RERANKER`: `true` or `false`, default `true`.
- `RAG_TEMPERATURE`: provider generation temperature, default `0.2`.
- `RAG_MIN_SCORE`: retrieval confidence threshold, default `0.08`.
- `RAG_MAX_HISTORY_TURNS`: session memory size, default `4`.

## Evaluate

```bash
PYTHONPATH=src python3 -m rag_qa.evaluate
```

This writes `evaluation_results.json` and prints metric rows.

## Cost Sensitivity

```bash
PYTHONPATH=src python3 -m rag_qa.cost_analysis
```

The sensitivity analysis covers `top_k` values `3`, `4`, `6`, reranker on/off, and temperatures `0.0`, `0.2`, `0.7`.

## Tests

```bash
python3 -m unittest discover -s tests
```

## Notes on Scanned PDFs

The included runnable demo uses Markdown for deterministic local execution. For scanned PDFs, the production ingestion path should run OCR first, store page-level text and page metadata, then pass extracted text through the same chunking and retrieval pipeline.
