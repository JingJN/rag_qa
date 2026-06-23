from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .models import Chunk, Document


SUPPORTED_SUFFIXES = {".md", ".txt"}


def load_documents(corpus_dir: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(corpus_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8")
        title = _extract_title(text) or path.stem.replace("_", " ").title()
        doc_id = _stable_id(str(path.relative_to(corpus_dir)))
        docs.append(Document(doc_id=doc_id, title=title, source=str(path), text=text))
    return docs


def chunk_documents(documents: list[Document], max_chars: int = 850, overlap: int = 120) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in documents:
        section = doc.title
        buffer: list[str] = []
        for block in _blocks(doc.text):
            heading = _heading(block)
            if heading:
                if buffer:
                    chunks.extend(_flush(doc, section, buffer, max_chars, overlap, len(chunks)))
                    buffer = []
                section = heading
                continue
            if block:
                buffer.append(block)
                if sum(len(item) for item in buffer) >= max_chars:
                    chunks.extend(_flush(doc, section, buffer, max_chars, overlap, len(chunks)))
                    buffer = []
        if buffer:
            chunks.extend(_flush(doc, section, buffer, max_chars, overlap, len(chunks)))
    return chunks


def _extract_title(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()
        if stripped:
            return stripped
    return ""


def _blocks(text: str) -> list[str]:
    normalized = text.replace("\r\n", "\n")
    parts = re.split(r"\n\s*\n", normalized)
    return [part.strip() for part in parts if part.strip()]


def _heading(block: str) -> str:
    first = block.splitlines()[0].strip()
    if first.startswith("#"):
        return first.lstrip("#").strip()
    return ""


def _flush(
    doc: Document,
    section: str,
    buffer: list[str],
    max_chars: int,
    overlap: int,
    offset: int,
) -> list[Chunk]:
    text = "\n".join(buffer).strip()
    windows: list[str] = []
    while len(text) > max_chars:
        cut = text.rfind("\n", 0, max_chars)
        if cut < max_chars // 2:
            cut = text.rfind("。", 0, max_chars)
        if cut < max_chars // 2:
            cut = text.rfind(". ", 0, max_chars)
        if cut < max_chars // 2:
            cut = max_chars
        windows.append(text[:cut].strip())
        text = text[max(0, cut - overlap) :].strip()
    if text:
        windows.append(text)
    chunks: list[Chunk] = []
    for index, window in enumerate(windows):
        chunk_id = f"{doc.doc_id}-{offset + index:04d}"
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc_id=doc.doc_id,
                title=doc.title,
                source=doc.source,
                text=window,
                section=section,
            )
        )
    return chunks


def _stable_id(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:10]
