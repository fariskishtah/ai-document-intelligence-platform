from __future__ import annotations

import hashlib
from dataclasses import dataclass

from app.document_loader import PageText


@dataclass
class TextChunk:
    chunk_id: str
    document_id: str
    file_name: str
    page: int
    text: str
    upload_timestamp: str | None = None

    def metadata(self) -> dict[str, str | int]:
        metadata: dict[str, str | int] = {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "file_name": self.file_name,
            "page": self.page,
        }
        if self.upload_timestamp:
            metadata["upload_timestamp"] = self.upload_timestamp
        return metadata


def chunk_pages(
    pages: list[PageText],
    document_id: str,
    file_name: str,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
    upload_timestamp: str | None = None,
) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    for page in pages:
        page_splits = _split_text(page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for page_chunk_index, chunk_text in enumerate(page_splits, start=1):
            chunk_text = chunk_text.strip()
            if not chunk_text:
                continue
            chunk_hash = hashlib.sha1(
                f"{document_id}:{page.page_number}:{page_chunk_index}:{chunk_text}".encode("utf-8")
            ).hexdigest()[:10]
            chunk_id = f"{document_id}:p{page.page_number}:c{page_chunk_index}:{chunk_hash}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    file_name=file_name,
                    page=page.page_number,
                    text=chunk_text,
                    upload_timestamp=upload_timestamp,
                )
            )
    return chunks


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if not text.strip():
        return []

    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_text(text)
    except ImportError:
        return _fallback_recursive_split(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def _fallback_recursive_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    chunk_size = max(chunk_size, 100)
    chunk_overlap = max(0, min(chunk_overlap, chunk_size // 2))
    separators = ["\n\n", "\n", ". ", " "]
    chunks: list[str] = []

    def split_block(block: str) -> None:
        block = block.strip()
        if not block:
            return
        if len(block) <= chunk_size:
            chunks.append(block)
            return
        for separator in separators:
            pieces = block.split(separator)
            if len(pieces) == 1:
                continue
            current = ""
            for piece in pieces:
                candidate = f"{current}{separator}{piece}" if current else piece
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    split_block(current)
                    current = piece
            split_block(current)
            return
        for start in range(0, len(block), chunk_size - chunk_overlap):
            chunks.append(block[start : start + chunk_size].strip())

    split_block(text)
    if chunk_overlap <= 0 or len(chunks) <= 1:
        return chunks

    overlapped: list[str] = []
    for index, chunk in enumerate(chunks):
        if index == 0:
            overlapped.append(chunk)
            continue
        previous_tail = chunks[index - 1][-chunk_overlap:]
        overlapped.append(f"{previous_tail} {chunk}".strip())
    return overlapped
