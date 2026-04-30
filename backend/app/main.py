import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.schemas import (
    ChatRequest,
    ChatResponse,
    ClassificationResponse,
    ExplainabilityReport,
    ExplainabilityRequest,
)
from app.services.classifier import ClimateFinanceClassifier
from app.services.district_checker import DistrictChecker
from app.services.explainability import ExplainabilityService
from app.services.ml_scorer import ClimateMLScorer
from app.services.ollama_client import OllamaClient
from app.services.retriever import SimpleRetriever
from app.services.sector_filter import SectorFilter
from app.services.text_extractor import TextExtractor

app = FastAPI(title=settings.app_name, version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

text_extractor = TextExtractor()
sector_filter = SectorFilter()
district_checker = DistrictChecker()
retriever = SimpleRetriever()
ollama_client = OllamaClient()
ml_scorer = ClimateMLScorer()
classifier = ClimateFinanceClassifier(
    retriever=retriever,
    ollama_client=ollama_client,
    ml_scorer=ml_scorer,
)
explainability_service = ExplainabilityService(ollama_client=ollama_client)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/classify-document", response_model=ClassificationResponse)
async def classify_document(file: UploadFile = File(...)) -> ClassificationResponse:
    try:
        _, text = await text_extractor.save_and_extract(file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Failed to parse file: {exc}") from exc

    sector_result = sector_filter.apply(text)
    if sector_result.should_skip:
        return ClassificationResponse(
            label="Not Climate Finance",
            mitigation_final_score=0.0,
            adaptation_final_score=0.0,
            threshold=settings.classification_threshold,
            bsr_code=sector_result.bsr_code,
            sector_weights={
                "mitigation": sector_result.mitigation_weight,
                "adaptation": sector_result.adaptation_weight,
            },
            summary=sector_result.reason,
            suggestions=[
                "Verify BSR mapping before finalizing rejection.",
                "Override manually if project has a clear climate component.",
            ],
        )

    district_risks = district_checker.detect(text)

    try:
        return await classifier.classify(
            text=text,
            sector_result=sector_result,
            district_risks=district_risks,
        )
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach Ollama at {settings.ollama_base_url}. {exc}",
        ) from exc


@app.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    try:
        answer = await ollama_client.chat(question=payload.question, context=payload.context)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Chat failed: {exc}") from exc
    return ChatResponse(answer=answer)


@app.post("/api/explainability-report", response_model=ExplainabilityReport)
async def explainability_report(payload: ExplainabilityRequest) -> ExplainabilityReport:
    try:
        return await explainability_service.generate(
            classification=payload.classification,
            question=payload.question,
        )
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Explainability report failed: {exc}") from exc
