from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from fastapi import UploadFile


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


class UnsupportedDocumentError(ValueError):
    """Raised when the upload format is not supported."""


@dataclass(frozen=True)
class PageText:
    page_number: int
    text: str


@dataclass(frozen=True)
class StoredUpload:
    document_id: str
    original_name: str
    path: Path
    file_size: int
    file_type: str


def sanitize_filename(filename: str) -> str:
    safe_name = Path(filename).name.strip() or "uploaded_document"
    safe_name = re.sub(r"[^A-Za-z0-9._ -]+", "_", safe_name)
    return safe_name.replace(" ", "_")


async def save_upload_file(
    upload_file: UploadFile,
    upload_dir: Path,
    document_id: str,
    max_upload_mb: int,
) -> StoredUpload:
    original_name = upload_file.filename or "uploaded_document"
    safe_name = sanitize_filename(original_name)
    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocumentError(
            f"Unsupported file type '{suffix}'. Supported formats: PDF, DOCX, TXT, MD."
        )

    upload_dir.mkdir(parents=True, exist_ok=True)
    destination = upload_dir / f"{document_id}_{safe_name}"
    max_bytes = max_upload_mb * 1024 * 1024
    size = 0

    with destination.open("wb") as output:
        while chunk := await upload_file.read(1024 * 1024):
            size += len(chunk)
            if size > max_bytes:
                destination.unlink(missing_ok=True)
                raise ValueError(f"File exceeds maximum upload size of {max_upload_mb} MB.")
            output.write(chunk)

    await upload_file.seek(0)
    return StoredUpload(
        document_id=document_id,
        original_name=original_name,
        path=destination,
        file_size=size,
        file_type=suffix.lstrip("."),
    )


def load_document_pages(path: Path) -> list[PageText]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    if suffix in {".txt", ".md"}:
        return _load_text(path)
    raise UnsupportedDocumentError(f"Unsupported file type '{suffix}'.")


def _load_pdf(path: Path) -> list[PageText]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF support requires the pypdf package.") from exc

    reader = PdfReader(str(path))
    pages: list[PageText] = []
    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append(PageText(page_number=index, text=text))
    return pages


def _load_docx(path: Path) -> list[PageText]:
    try:
        from docx import Document as DocxDocument
    except ImportError as exc:
        raise RuntimeError("DOCX support requires the python-docx package.") from exc

    document = DocxDocument(str(path))
    blocks = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    return [PageText(page_number=1, text="\n".join(blocks))]


def _read_text_with_fallback(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def _load_text(path: Path) -> list[PageText]:
    text = _read_text_with_fallback(path)
    raw_pages = text.split("\f")
    return [
        PageText(page_number=index, text=page)
        for index, page in enumerate(raw_pages, start=1)
        if page.strip()
    ]


def non_empty_pages(pages: Iterable[PageText]) -> list[PageText]:
    return [page for page in pages if page.text.strip()]

