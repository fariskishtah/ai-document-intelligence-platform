"""Report export helpers."""

from __future__ import annotations

import io
from datetime import datetime, timezone

from app.schemas import Source


def export_report_pdf(title: str, markdown: str, sources: list[Source]) -> bytes:
    """Export a Markdown-like report to PDF using ReportLab."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    except ImportError as exc:
        raise RuntimeError("PDF export requires the reportlab package.") from exc

    buffer = io.BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=letter, title=title)
    styles = getSampleStyleSheet()
    story = [
        Paragraph(title, styles["Title"]),
        Paragraph(f"Generated: {datetime.now(timezone.utc).isoformat()}", styles["Normal"]),
        Spacer(1, 12),
    ]
    for line in markdown.splitlines():
        stripped = line.strip()
        if not stripped:
            story.append(Spacer(1, 8))
        elif stripped.startswith("# "):
            story.append(Paragraph(stripped[2:], styles["Title"]))
        elif stripped.startswith("## "):
            story.append(Paragraph(stripped[3:], styles["Heading2"]))
        elif stripped.startswith("### "):
            story.append(Paragraph(stripped[4:], styles["Heading3"]))
        else:
            story.append(Paragraph(stripped, styles["BodyText"]))
    if sources:
        story.append(Spacer(1, 12))
        story.append(Paragraph("Source List", styles["Heading2"]))
        for source in sources:
            story.append(
                Paragraph(
                    f"{source.file_name}, page {source.page}, chunk {source.chunk_id}",
                    styles["BodyText"],
                )
            )
    document.build(story)
    return buffer.getvalue()

