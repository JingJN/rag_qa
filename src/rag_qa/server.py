from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .config import Settings
from .service import RAGService


def make_handler(service: RAGService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "RAGQADemo/0.1"

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._json(200, service.health())
            else:
                self._json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/chat":
                self._json(404, {"error": "not_found"})
                return
            try:
                payload = self._read_json()
                question = str(payload.get("question", "")).strip()
                if not question:
                    self._json(400, {"error": "question is required"})
                    return
                response = service.ask(
                    question=question,
                    session_id=str(payload.get("session_id") or "default"),
                    top_k=_optional_int(payload.get("top_k")),
                    temperature=_optional_float(payload.get("temperature")),
                    reranker_enabled=payload.get("reranker_enabled"),
                )
                self._json(200, asdict(response))
            except json.JSONDecodeError:
                self._json(400, {"error": "invalid_json"})
            except Exception as exc:  # pragma: no cover - final safety net for demo server
                self._json(500, {"error": "internal_error", "detail": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("content-length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            return json.loads(raw or "{}")

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("content-type", "application/json; charset=utf-8")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def run(host: str = "127.0.0.1", port: int = 8000) -> None:
    service = RAGService(Settings.from_env())
    httpd = ThreadingHTTPServer((host, port), make_handler(service))
    print(f"RAG QA demo listening on http://{host}:{port}")
    print(f"Loaded {service.document_count} documents / {service.chunk_count} chunks")
    httpd.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RAG QA demo HTTP server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    args = parser.parse_args()
    run(host=args.host, port=args.port)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


if __name__ == "__main__":
    main()
