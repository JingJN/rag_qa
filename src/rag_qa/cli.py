from __future__ import annotations

from dataclasses import asdict
import json

from .service import RAGService


def main() -> None:
    service = RAGService()
    print("RAG QA interactive CLI. Empty input exits.")
    session_id = "cli"
    while True:
        question = input("question> ").strip()
        if not question:
            break
        response = service.ask(question, session_id=session_id)
        print(json.dumps(asdict(response), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
