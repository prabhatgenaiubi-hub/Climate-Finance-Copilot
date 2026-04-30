# Climate Finance Copilot - Implementation Guide

This document explains what has been implemented, how each part works, and how to run and verify the system end-to-end.

## 0. Latest Revision Notes

This guide now reflects the latest changes where:

- classification is ML-first by default (`CLASSIFICATION_ENGINE=ml_hybrid`)
- the classifier supports 3 engines: `ml_hybrid`, `llm_hybrid`, `hybrid_ml_llm`
- segment evidence includes `ml_climate_score`
- explainability report includes ML score drivers and detailed score components
- ML loading is strict: it expects a trained checkpoint path/repo (no random classification head fallback)

## 1. What You Have Built

You currently have a full-stack generative AI application with:

- Frontend: React UI (tab-based dashboard)
- Backend: FastAPI APIs
- ML integration: transformer-based segment classifier (internship-style)
- Local LLM integration: Ollama (for assistant, explainability narrative, and optional hybrid scoring)
- Explainability: structured score breakdown + report generation

The system classifies uploaded documents into:

- Mitigation
- Adaptation
- Both Mitigation and Adaptation
- Not Climate Finance

and now also generates a formal explainability report for MSME/internal review.

## 2. High-Level Architecture

The project is split into two main folders:

- `frontend/` - user interface
- `backend/` - API and classification logic

Main backend modules:

- `backend/app/main.py` - API routes
- `backend/app/services/text_extractor.py` - upload parsing
- `backend/app/services/sector_filter.py` - BSR code filtering and weighting
- `backend/app/services/district_checker.py` - district risk detection
- `backend/app/services/retriever.py` - retrieval context from local knowledge docs
- `backend/app/services/classifier.py` - scoring + final classification
- `backend/app/services/ml_scorer.py` - ML segment relevance scorer
- `backend/app/services/ollama_client.py` - Ollama communication
- `backend/app/services/explainability.py` - explainability report generation
- `backend/scripts/train_climate_classifier.py` - fine-tuning script for internship-style model

Main frontend modules:

- `frontend/src/App.jsx` - full dashboard with left tabs and right content
- `frontend/src/styles.css` - full-screen dashboard styling

## 3. End-to-End Processing Flow

When a user uploads a file and clicks "Run Classification":

1. Frontend posts file to `POST /api/classify-document`.
2. Backend extracts text from PDF/DOCX/TXT.
3. Sector filter detects BSR code and applies mitigation/adaptation weights.
4. District checker identifies district names and climate risk signals.
5. Document is chunked into text segments.
6. For each segment:
   - keyword scores are computed
   - risk-action score is computed
   - retrieval score (RAG-like) is computed
   - ML model gives climate-finance relevance probability
   - optional LLM score is included for hybrid modes
7. Segment scores are combined into raw mitigation/adaptation scores.
8. Raw scores are scaled using sector weights.
9. Threshold logic assigns final label.
10. API returns final scores, label, summary, and segment-level evidence.

## 4. Backend Features Implemented

## 4.1 Text Extraction

File: `backend/app/services/text_extractor.py`

Supported formats:

- `.txt`
- `.pdf`
- `.docx`

Behavior:

- Uploaded raw file is saved under `backend/data/raw/`
- Extracted text is saved under `backend/data/processed/`
- Unsupported extension returns clear error

## 4.2 Sector Filter (BSR-aware)

File: `backend/app/services/sector_filter.py`  
Data file: `backend/data/sector_mapping.csv`

Behavior:

- Detects BSR code pattern in text
- Fetches mitigation/adaptation weights from CSV
- Supports early-exit for sectors marked not climate finance

Output includes:

- detected BSR code
- mitigation weight
- adaptation weight
- skip flag and reason

## 4.3 District Risk Detection

File: `backend/app/services/district_checker.py`  
Data file: `backend/data/district_risks.csv`

Behavior:

- Scans document text for district mentions
- Maps detected districts to risk type and risk level
- Returns a list of district-risk objects used by classifier

## 4.4 Retrieval (RAG-like Context)

File: `backend/app/services/retriever.py`  
Knowledge folders:

- `backend/documents/mitigation_knowledge/`
- `backend/documents/adaptation_knowledge/`

Behavior:

- Loads text/PDF/DOCX knowledge files
- Chunks knowledge into searchable units
- Uses TF-IDF + cosine similarity
- Returns top matching chunks for each segment

## 4.5 Classification Engine

File: `backend/app/services/classifier.py`

Per-segment score components:

- `keyword_mitigation_score`
- `keyword_adaptation_score`
- `risk_action_score`
- `rag_score`
- `ml_climate_score`
- `llm_mitigation_score`
- `llm_adaptation_score`

Default engine (`ml_hybrid`) formulas:

- Mitigation segment score = `0.35*keyword + 0.20*rag + 0.45*ml`
- Adaptation segment score = `0.30*keyword + 0.15*rag + 0.20*risk_action + 0.35*ml`

Other supported engines:

- `llm_hybrid`
- `hybrid_ml_llm`

`llm_hybrid` formulas:

- Mitigation segment score = `0.35*keyword + 0.25*rag + 0.40*llm_mitigation`
- Adaptation segment score = `0.25*keyword + 0.20*rag + 0.35*llm_adaptation + 0.20*risk_action`

`hybrid_ml_llm` formulas:

- `climate_signal = 0.60*ml + 0.40*max(llm_mitigation, llm_adaptation)`
- Mitigation segment score = `0.30*keyword + 0.20*rag + 0.30*climate_signal + 0.20*llm_mitigation`
- Adaptation segment score = `0.25*keyword + 0.15*rag + 0.20*risk_action + 0.20*climate_signal + 0.20*llm_adaptation`

Final score formulas:

- `mitigation_final = avg(segment_mitigation) * 2.2 * mitigation_sector_weight`
- `adaptation_final = avg(segment_adaptation) * 2.2 * adaptation_sector_weight`

Decision rule:

- both >= threshold => `Both Mitigation and Adaptation`
- only mitigation >= threshold => `Mitigation`
- only adaptation >= threshold => `Adaptation`
- else => `Not Climate Finance`

## 4.6 Ollama Integration

File: `backend/app/services/ollama_client.py`

Implemented methods:

- `score_segment(...)` - structured JSON scoring prompt (used in LLM/hybrid modes)
- `chat(...)` - free-form assistant response with context

Model and endpoint are configurable via `.env`:

- `OLLAMA_BASE_URL`
- `OLLAMA_MODEL`

## 4.7 ML Model Integration (Internship-style)

Files:

- `backend/app/services/ml_scorer.py`
- `backend/scripts/train_climate_classifier.py`

Default ML flow:

- Loads fine-tuned model from `ML_MODEL_PATH`
- Also supports explicit remote fine-tuned model repo id via `ML_MODEL_PATH`
- Expected labels: `0=not climate finance`, `1=climate finance`
- Returns segment-level climate relevance probability used in final scoring
- If no trained checkpoint is available, scorer returns a deterministic fallback climate relevance score (segment-specific) with warning text

Important behavior:

- The implementation does **not** silently use a random untrained classification head.
- For reliable ML scoring, provide a trained checkpoint (local or remote).

Training:

- Dataset format: columns `text`, `label`
- Script fine-tunes `ML_BASE_MODEL` (default `climatebert/distilroberta-base-climate-f`) and saves model/tokenizer

## 4.8 Explainability Report (New)

Files:

- `backend/app/services/explainability.py`
- `backend/app/schemas.py`
- `backend/app/main.py` (`POST /api/explainability-report`)

What it generates:

- final label and final scores
- threshold and BSR context
- sector weights used
- deterministic decision logic
- scoring methodology text
- top model drivers
- top segment evidence (with scores and hits)
- narrative explanation
- full markdown report output

This is the feature needed for MSME explainability.

## 5. API Endpoints Implemented

## 5.1 Health

- Method: `GET`
- Route: `/api/health`
- Purpose: server liveness check

## 5.2 Classification

- Method: `POST`
- Route: `/api/classify-document`
- Input: multipart file upload (`file`)
- Output: structured classification payload with scores and evidence

## 5.3 Chat

- Method: `POST`
- Route: `/api/chat`
- Input: `{ question, context }`
- Output: `{ answer }`

## 5.4 Explainability Report

- Method: `POST`
- Route: `/api/explainability-report`
- Input:
  - `classification` object (same as classify response)
  - optional `question` (analyst focus)
- Output:
  - structured explainability report
  - markdown report text for copy/export

## 6. Frontend Features Implemented

File: `frontend/src/App.jsx`

The UI is a split workspace:

- left side: feature tabs
- right side: active feature panel

Tabs:

1. `Document Intake`
2. `Classification Output`
3. `Follow-up Assistant`

Implemented UX behavior:

- classify button disabled until file selected
- auto-switch to `Classification Output` after successful classification
- displays final scores and threshold meter cards
- displays district risks and segment evidence
- segment evidence includes ML score (`ml_climate_score`)
- assistant supports:
  - regular follow-up Q/A
  - explicit "Generate Explainability Report" action
- explainability report is shown in markdown form in the assistant panel

## 7. Data and Configuration Files

Backend config:

- `backend/.env.example`
- `CLASSIFICATION_ENGINE`
- `ML_MODEL_PATH`
- `ML_BASE_MODEL`
- `CLASSIFICATION_THRESHOLD`
- `RAG_TOP_K`
- `MAX_CHUNK_WORDS`
- `CHUNK_OVERLAP_WORDS`

Core static data:

- `backend/data/sector_mapping.csv`
- `backend/data/district_risks.csv`
- `backend/data/district_risks.updated.csv` (if present, backend auto-prioritizes this merged file)

Knowledge documents for retrieval:

- `backend/documents/mitigation_knowledge/*`
- `backend/documents/adaptation_knowledge/*`

## 8. Run Instructions (Local)

## Backend

```powershell
cd backend
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload --port 8000
```

## ML Training

```powershell
cd backend
. .\.venv\Scripts\Activate.ps1
python scripts\train_climate_classifier.py --data-path path\to\dataset.csv --output-dir models\climatefinance_distilroberta
```

## Ollama

```powershell
ollama pull llama3.1:8b
ollama serve
```

## Frontend

```powershell
cd frontend
npm install
npm run dev
```

## 9. How to Validate Step by Step

1. Open frontend UI.
2. Go to `Document Intake`.
3. Upload sample note and click `Run Classification`.
4. Move to `Classification Output` tab and confirm:
   - label
   - mitigation/adaptation scores
   - segment evidence visible
5. Move to `Follow-up Assistant` tab.
6. Click `Generate Explainability Report`.
7. Confirm report includes:
   - decision logic
   - methodology
   - key drivers
   - top segment score evidence
8. Confirm `Classification Output` segment cards show ML score (`ML:` value).
9. Optional sanity check: if no trained ML checkpoint exists, segment explanation should mention deterministic fallback climate relevance scoring.

## 10. Current Scope and Next Improvements

Already implemented:

- explainability report generation
- score breakdown exposure
- ML-first classification engine (internship-style adaptation)
- tabbed workflow UI

Potential next upgrades:

- downloadable PDF/Word explainability report
- audit trail storage (DB) for each run
- digital signature or reviewer approval workflow
- richer retrieval (FAISS embeddings) and citation-level evidence links
