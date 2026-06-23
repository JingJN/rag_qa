from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    corpus_dir: Path = ROOT / "data" / "knowledge_base"
    logs_dir: Path = ROOT / "logs"
    top_k: int = 4
    min_score: float = 0.08
    reranker_enabled: bool = True
    temperature: float = 0.2
    max_history_turns: int = 4

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            corpus_dir=Path(os.getenv("RAG_CORPUS_DIR", ROOT / "data" / "knowledge_base")),
            logs_dir=Path(os.getenv("RAG_LOGS_DIR", ROOT / "logs")),
            top_k=int(os.getenv("RAG_TOP_K", "4")),
            min_score=float(os.getenv("RAG_MIN_SCORE", "0.08")),
            reranker_enabled=os.getenv("RAG_RERANKER", "true").lower() not in {"0", "false", "no"},
            temperature=float(os.getenv("RAG_TEMPERATURE", "0.2")),
            max_history_turns=int(os.getenv("RAG_MAX_HISTORY_TURNS", "4")),
        )
