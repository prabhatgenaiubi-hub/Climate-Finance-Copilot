from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from docx import Document
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.config import DOCS_DIR, settings


@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float


class SimpleRetriever:
    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.chunks: list[RetrievedChunk] = []
        self.matrix = None
        self._ready = False

    def query(self, query_text: str, top_k: int | None = None) -> list[RetrievedChunk]:
        self._ensure_ready()
        if not self.chunks or self.matrix is None:
            return []

        k = top_k or settings.rag_top_k
        query_vector = self.vectorizer.transform([query_text])
        scores = cosine_similarity(query_vector, self.matrix).flatten()
        best_idx = np.argsort(scores)[::-1][:k]
        return [
            RetrievedChunk(
                text=self.chunks[i].text,
                source=self.chunks[i].source,
                score=float(scores[i]),
            )
            for i in best_idx
            if float(scores[i]) > 0
        ]

    def _ensure_ready(self) -> None:
        if self._ready:
            return
        docs = self._load_documents()
        if docs:
            self.chunks = docs
            self.matrix = self.vectorizer.fit_transform([c.text for c in docs])
        self._ready = True

    def _load_documents(self) -> list[RetrievedChunk]:
        if not DOCS_DIR.exists():
            return []

        chunks: list[RetrievedChunk] = []
        for file_path in DOCS_DIR.rglob("*"):
            if file_path.is_dir():
                continue
            if file_path.suffix.lower() not in {".txt", ".pdf", ".docx"}:
                continue
            text = self._read_file(file_path)
            for chunk in self._chunk_text(text):
                chunks.append(
                    RetrievedChunk(
                        text=chunk,
                        source=str(file_path.relative_to(DOCS_DIR)),
                        score=0.0,
                    )
                )
        return chunks

    @staticmethod
    def _read_file(path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix == ".txt":
            return path.read_text(encoding="utf-8", errors="ignore")
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            return "\n".join([page.extract_text() or "" for page in reader.pages])
        if suffix == ".docx":
            doc = Document(str(path))
            return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
        return ""

    @staticmethod
    def _chunk_text(text: str, size: int = 170, overlap: int = 30) -> list[str]:
        words = text.split()
        if not words:
            return []
        chunks: list[str] = []
        start = 0
        while start < len(words):
            end = min(start + size, len(words))
            chunk = " ".join(words[start:end]).strip()
            if chunk:
                chunks.append(chunk)
            if end == len(words):
                break
            start = max(0, end - overlap)
        return chunks
