# Climate Finance Copilot (React + FastAPI + Ollama + ML)

This project is based on the internship report pipeline and adapted to your requested stack:
- Frontend: React (Vite)
- Backend: FastAPI
- ML classifier: fine-tunable transformer (internship-style)
- LLM: Ollama (`llama3.1:8b`) for assistant and optional hybrid scoring

## How This Maps to the Report

The report described a 5-step flow. This project follows the same structure:
1. Text extraction: upload PDF/DOCX/TXT and convert to text
2. Sector filter: detect BSR code and apply weighted filtering
3. District-risk check: detect district mentions and map hazard signals
4. Retrieval context: fetch top related chunks from local knowledge docs
5. Classification: combine keyword score + retrieval score + ML score (default)

## Folder Structure

```text
backend/
  app/
    main.py
    services/
  data/
    sector_mapping.csv
    district_risks.csv
  documents/
    mitigation_knowledge/
    adaptation_knowledge/
frontend/
  src/
```

## Backend Setup

```powershell
cd backend
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload --port 8000
```

## ML Classifier Training (Internship-style)

Prepare a labeled dataset with columns:
- `text` (segment text)
- `label` (`0` for not-climate-finance, `1` for climate-finance)

Then run:

```powershell
cd backend
. .\.venv\Scripts\Activate.ps1
python scripts\train_climate_classifier.py --data-path path\to\dataset.csv --output-dir models\climatefinance_distilroberta
```

The API will automatically use this fine-tuned model path when `CLASSIFICATION_ENGINE=ml_hybrid`.

## Frontend Setup

```powershell
cd frontend
npm install
npm run dev
```

Frontend URL: `http://localhost:5173`  
Backend URL: `http://localhost:8000`

## Ollama Setup

```powershell
ollama pull llama3.1:8b
ollama serve
```

If Ollama runs on a different host/port, update `backend/.env`.

## Classification Engine Modes

Set in `backend/.env`:

- `CLASSIFICATION_ENGINE=ml_hybrid` (default, ML-first)
- `CLASSIFICATION_ENGINE=llm_hybrid` (LLM scoring)
- `CLASSIFICATION_ENGINE=hybrid_ml_llm` (combined)

## Next Improvements

- Add OCR fallback for scanned PDFs in `text_extractor.py`
- Replace TF-IDF retrieval with vector DB (FAISS/Chroma)
- Store analyst feedback and add a retraining pipeline
- Add authentication and role-based review workflow
