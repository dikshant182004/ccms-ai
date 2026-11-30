# Architecture

```mermaid
flowchart TD
 A[PDF upload] --> B[PyMuPDF page extraction]
 B --> C[Document extraction node: Pydantic PetitionData]
 C --> D[Party specialist]
 C --> E[Department specialist]
 D --> F[Deterministic validation and aggregation]
 E --> F
 F --> G[ClassificationResponse]
```

The extraction node runs once. Party and department nodes fan out in the same LangGraph super-step and fan in at validation. Both specialists receive the same Pydantic representation, not the PDF again.

## Why no judge on every request?
Canonical department membership, party/department consistency, extraction warnings and evidence checks are deterministic. An LLM judge would add cost and latency without being required for normal validation. Escalation is represented by needs_review.

## Limitations to validate
- Respondent extraction is a deterministic baseline in no-key mode; complex layouts require evaluation.
- The seven historical aliases are normalization candidates, not legal equivalence claims. Verify mappings.
- Mixed State/Central respondents cannot be fully represented by the API's single party field; always review.
- Confidence is an evidence-strength heuristic, not calibrated probability.
- The training script uses exact-duplicate removal and random stratified holdout. Add template/family-aware splits and near-duplicate analysis before relying on metrics.
- Scanned PDFs fail clearly; OCR is a follow-up.

## Privacy
PDF bytes are processed in memory and not persisted. LLM mode sends extracted text only to the configured provider. Before production add authentication, authorization, rate limiting, malware scanning, PII-safe logs, encrypted transport, retention/deletion controls and an approved data-processing arrangement. Never log raw petition text.
