# AI Report Generator

The report generator creates grounded, structured reports from selected uploaded documents.

## Agentic Workflow

1. Understand the report request.
2. Retrieve relevant chunks from selected documents.
3. Group evidence by source and topic.
4. Generate an outline.
5. Draft sections from retrieved evidence.
6. Verify that important claims have source support.
7. Attach citations.
8. Return Markdown, JSON, and optional PDF export.

## Report Sections

- Title
- Executive summary
- Key findings
- Evidence from documents
- Comparison between sources
- Risks and limitations
- Conclusion
- Sources

## Mock Mode

When no LLM API key exists, the generator produces a deterministic report using retrieved chunk summaries. This keeps local demos and CI runnable.

## PDF Export

PDF export uses ReportLab. If ReportLab is unavailable, Markdown and JSON export remain available.

## Limitations

- Mock mode is extractive rather than fully generative.
- Report quality depends on retrieval quality.
- Long-form factual synthesis should be reviewed by a human for high-stakes use cases.

