from __future__ import annotations

import re
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

from docx import Document
from fastapi import UploadFile
from pypdf import PdfReader

from app.config import PROCESSED_DIR, RAW_DIR


class TextExtractor:
    async def save_and_extract(self, upload_file: UploadFile) -> tuple[Path, str]:
        content = await upload_file.read()
        safe_name = self._safe_filename(upload_file.filename or "document.txt")
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        raw_path = RAW_DIR / f"{timestamp}_{safe_name}"
        raw_path.write_bytes(content)

        text = self._extract_text(raw_path.suffix.lower(), content)
        processed_path = PROCESSED_DIR / f"{raw_path.stem}.txt"
        processed_path.write_text(text, encoding="utf-8")
        return processed_path, text

    @staticmethod
    def _safe_filename(filename: str) -> str:
        return re.sub(r"[^A-Za-z0-9._-]", "_", filename)

    def _extract_text(self, extension: str, content: bytes) -> str:
        if extension == ".txt":
            return self._extract_txt(content)
        if extension == ".pdf":
            return self._extract_pdf(content)
        if extension == ".docx":
            return self._extract_docx(content)
        raise ValueError("Unsupported file type. Please upload PDF, DOCX, or TXT.")

    @staticmethod
    def _extract_txt(content: bytes) -> str:
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            return content.decode("latin-1", errors="ignore")

    @staticmethod
    def _extract_pdf(content: bytes) -> str:
        reader = PdfReader(BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        joined = "\n".join(pages).strip()
        if len(joined) < 50:
            joined += (
                "\n\n[Note] Very little text extracted from PDF. "
                "If this is a scanned PDF, add OCR in this service."
            )
        return joined

    @staticmethod
    def _extract_docx(content: bytes) -> str:
        doc = Document(BytesIO(content))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs)

