from __future__ import annotations

from app.chunker import chunk_pages
from app.document_loader import PageText


def test_chunk_pages_preserves_page_metadata_and_unique_ids() -> None:
    page_one = "Refund Policy\n" + ("Customers may request refunds within 30 days. " * 12)
    page_two = "Security Policy\n" + ("All customer records are encrypted at rest. " * 12)

    chunks = chunk_pages(
        pages=[PageText(page_number=1, text=page_one), PageText(page_number=2, text=page_two)],
        document_id="doc-123",
        file_name="policy.txt",
        chunk_size=220,
        chunk_overlap=40,
    )

    assert len(chunks) >= 2
    assert {chunk.page for chunk in chunks} == {1, 2}
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert all(chunk.document_id == "doc-123" for chunk in chunks)
    assert all(chunk.file_name == "policy.txt" for chunk in chunks)

