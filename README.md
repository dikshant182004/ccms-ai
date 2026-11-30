# CCMS AI — Court Petition Classification

Prototype for the synthetic CCMS case study. It extracts petition facts, classifies the answering party (State / Central / Private), recommends a Tamil Nadu department for State matters, and returns evidence plus a review flag.

## Architecture
1. PyMuPDF extracts page-aware text.
2. A document-understanding node creates validated Pydantic `PetitionData`.
3. LangGraph fans out to independent party and department specialists in parallel.
4. Deterministic aggregation validates the canonical department list, party/department consistency, evidence and review conditions.
5. Ambiguous cases are flagged; no LLM judge runs on every request.

With `LLM_ENABLED=true` and `OPENAI_API_KEY`, three structured-output calls run (extraction, party and department); the two classifiers run concurrently. Without credentials, the same graph runs a conservative deterministic baseline, so API/tests work offline.

## Run locally
Python 3.12+:
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000 and /docs. Default model: `gpt-4.1-mini`.

## API
```bash
curl -X POST http://127.0.0.1:8000/api/classify -F "file=@petition.pdf"
```
Returns exactly `party`, `department`, `confidence`, `needs_review`, `evidence`, and optional `reason`. Department is null for Central/Private and for State cases where responsibility is unclear.

## Dataset
The 1,500 PDFs and labels are not committed (large and may contain personal identifiers, despite the case pack being synthetic). Copy `labels.csv` and `petitions/` from the assignment ZIP into `data/`. The canonical 38-department `departments.csv` is included. Runtime classification does not require the training dataset.

## Train baseline
```bash
python scripts/train_baselines.py --data-dir data --output-dir artifacts
```
This trains TF-IDF + LogisticRegression party and department baselines, normalizes the seven historical department aliases, excludes State records with missing department labels, and writes a label audit. The split is a first baseline only; add template/family-aware splitting and near-duplicate analysis before trusting metrics.

## Tests
```bash
pytest -q
```
No API key or network access required.

## Privacy and limitations
PDF bytes are processed in memory and not persisted. LLM mode sends extracted text (not PDF bytes) to the configured provider. The confidence score is an evidence-strength heuristic, not a calibrated probability. Mixed State/Central respondents are flagged because the API only permits one party. OCR for scanned PDFs, authentication, rate limiting, malware scanning, PII-safe observability, approved data processing and production retention controls remain deployment work. This is decision support, not legal advice or an autonomous filing decision.

## References
- [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [LangGraph multi-agent orchestration with FastAPI](https://github.com/Furkan-Gulsen/langgraph-agentic-orchestration)
- [LangGraph + FastAPI example](https://github.com/salada-dados/langgraph-fastapi-example)
- [LangGraph + FastAPI + Pydantic example](https://github.com/michalzagrodzki/ai-agent-langgraph-example)
See docs/architecture.md.
