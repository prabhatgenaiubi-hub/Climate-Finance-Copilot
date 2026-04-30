from __future__ import annotations

from statistics import fmean

from app.config import settings
from app.schemas import ClassificationResponse, DistrictRisk, SegmentScore
from app.services.ml_scorer import ClimateMLScorer
from app.services.ollama_client import OllamaClient
from app.services.retriever import SimpleRetriever
from app.services.sector_filter import SectorFilterResult

MITIGATION_KEYWORDS = [
    "solar",
    "wind",
    "renewable",
    "energy efficiency",
    "electric vehicle",
    "decarbonization",
    "battery storage",
    "green hydrogen",
]

ADAPTATION_KEYWORDS = [
    "flood protection",
    "drainage improvement",
    "drought resistant",
    "climate resilience",
    "embankment",
    "water conservation",
    "heat action plan",
    "disaster resilient",
]

ACTIONS_TO_RISK = {
    "flood": ["embankment", "stormwater drain", "flood barrier"],
    "drought": ["micro irrigation", "rainwater harvesting", "drip irrigation"],
    "cyclone": ["wind-resistant design", "cyclone shelter", "reinforced roofing"],
    "landslide": ["slope stabilization", "retaining wall", "drainage channel"],
    "snowfall": ["insulated roofing", "snow load design", "avalanche barrier"],
}


class ClimateFinanceClassifier:
    def __init__(
        self,
        retriever: SimpleRetriever,
        ollama_client: OllamaClient,
        ml_scorer: ClimateMLScorer,
    ) -> None:
        self.retriever = retriever
        self.ollama = ollama_client
        self.ml_scorer = ml_scorer

    async def classify(
        self,
        text: str,
        sector_result: SectorFilterResult,
        district_risks: list[DistrictRisk],
    ) -> ClassificationResponse:
        chunks = self._chunk_text(
            text=text,
            max_words=settings.max_chunk_words,
            overlap=settings.chunk_overlap_words,
        )
        if not chunks:
            chunks = [text[:1500]]

        segment_scores: list[SegmentScore] = []
        risk_context = self._build_risk_context(district_risks)
        engine = settings.classification_engine.lower().strip()

        for index, chunk in enumerate(chunks[:14], start=1):
            mitigation_kw_score, mitigation_kw_hits = self._keyword_score(chunk, MITIGATION_KEYWORDS, 0.18)
            adaptation_kw_score, adaptation_kw_hits = self._keyword_score(chunk, ADAPTATION_KEYWORDS, 0.18)
            risk_action_score, risk_hits = self._risk_action_score(chunk, district_risks)

            retrieved = self.retriever.query(chunk, top_k=settings.rag_top_k)
            rag_score = retrieved[0].score if retrieved else 0.0
            rag_context = "\n".join([f"- {r.source}: {r.text[:220]}" for r in retrieved[:3]])

            ml_climate_score, ml_explanation = self.ml_scorer.score(chunk)
            llm_mitigation, llm_adaptation, llm_explanation = await self._llm_scores(
                engine=engine,
                chunk=chunk,
                rag_context=rag_context,
                risk_context=risk_context,
            )

            mitigation_score, adaptation_score = self._combine_scores(
                engine=engine,
                mitigation_kw_score=mitigation_kw_score,
                adaptation_kw_score=adaptation_kw_score,
                risk_action_score=risk_action_score,
                rag_score=rag_score,
                ml_climate_score=ml_climate_score,
                llm_mitigation=llm_mitigation,
                llm_adaptation=llm_adaptation,
            )

            explanation = self._merge_explanations(engine, ml_explanation, llm_explanation)
            segment_scores.append(
                SegmentScore(
                    segment_index=index,
                    keyword_mitigation_score=round(mitigation_kw_score, 3),
                    keyword_adaptation_score=round(adaptation_kw_score, 3),
                    risk_action_score=round(risk_action_score, 3),
                    ml_climate_score=round(ml_climate_score, 3),
                    mitigation_score=round(min(mitigation_score, 1.0), 3),
                    adaptation_score=round(min(adaptation_score, 1.0), 3),
                    rag_score=round(rag_score, 3),
                    llm_mitigation_score=round(llm_mitigation, 3),
                    llm_adaptation_score=round(llm_adaptation, 3),
                    keyword_hits=sorted(set(mitigation_kw_hits + adaptation_kw_hits)),
                    risk_action_hits=sorted(set(risk_hits)),
                    explanation=explanation,
                )
            )

        mitigation_raw = fmean([s.mitigation_score for s in segment_scores]) if segment_scores else 0.0
        adaptation_raw = fmean([s.adaptation_score for s in segment_scores]) if segment_scores else 0.0

        mitigation_final = round(mitigation_raw * 2.2 * sector_result.mitigation_weight, 3)
        adaptation_final = round(adaptation_raw * 2.2 * sector_result.adaptation_weight, 3)

        label = self._pick_label(mitigation_final, adaptation_final)
        summary = self._build_summary(label, mitigation_final, adaptation_final, sector_result, district_risks)
        suggestions = self._build_suggestions(label, engine)

        return ClassificationResponse(
            label=label,
            mitigation_final_score=mitigation_final,
            adaptation_final_score=adaptation_final,
            threshold=settings.classification_threshold,
            bsr_code=sector_result.bsr_code,
            sector_weights={
                "mitigation": sector_result.mitigation_weight,
                "adaptation": sector_result.adaptation_weight,
            },
            districts=district_risks,
            segment_scores=segment_scores[:8],
            summary=summary,
            suggestions=suggestions,
        )

    async def _llm_scores(
        self,
        engine: str,
        chunk: str,
        rag_context: str,
        risk_context: str,
    ) -> tuple[float, float, str]:
        if engine not in {"llm_hybrid", "hybrid_ml_llm"}:
            return 0.0, 0.0, "LLM scoring disabled for current engine."
        llm_scores = await self.ollama.score_segment(chunk, rag_context, risk_context)
        return (
            float(llm_scores.get("mitigation_score", 0.0)),
            float(llm_scores.get("adaptation_score", 0.0)),
            str(llm_scores.get("explanation", "")) or "No LLM explanation available.",
        )

    @staticmethod
    def _combine_scores(
        engine: str,
        mitigation_kw_score: float,
        adaptation_kw_score: float,
        risk_action_score: float,
        rag_score: float,
        ml_climate_score: float,
        llm_mitigation: float,
        llm_adaptation: float,
    ) -> tuple[float, float]:
        if engine == "llm_hybrid":
            mitigation_score = 0.35 * mitigation_kw_score + 0.25 * rag_score + 0.40 * llm_mitigation
            adaptation_score = (
                0.25 * adaptation_kw_score
                + 0.20 * rag_score
                + 0.35 * llm_adaptation
                + 0.20 * risk_action_score
            )
            return mitigation_score, adaptation_score

        if engine == "hybrid_ml_llm":
            climate_signal = 0.6 * ml_climate_score + 0.4 * max(llm_mitigation, llm_adaptation)
            mitigation_score = (
                0.30 * mitigation_kw_score
                + 0.20 * rag_score
                + 0.30 * climate_signal
                + 0.20 * llm_mitigation
            )
            adaptation_score = (
                0.25 * adaptation_kw_score
                + 0.15 * rag_score
                + 0.20 * risk_action_score
                + 0.20 * climate_signal
                + 0.20 * llm_adaptation
            )
            return mitigation_score, adaptation_score

        # Default: ml_hybrid (closest to internship ML-heavy pattern)
        mitigation_score = 0.35 * mitigation_kw_score + 0.20 * rag_score + 0.45 * ml_climate_score
        adaptation_score = (
            0.30 * adaptation_kw_score
            + 0.15 * rag_score
            + 0.20 * risk_action_score
            + 0.35 * ml_climate_score
        )
        return mitigation_score, adaptation_score

    @staticmethod
    def _merge_explanations(engine: str, ml_explanation: str, llm_explanation: str) -> str:
        if engine == "ml_hybrid":
            return ml_explanation
        if engine == "llm_hybrid":
            return llm_explanation
        return f"{ml_explanation} {llm_explanation}".strip()

    @staticmethod
    def _chunk_text(text: str, max_words: int, overlap: int) -> list[str]:
        words = text.split()
        if not words:
            return []
        chunks: list[str] = []
        start = 0
        while start < len(words):
            end = min(start + max_words, len(words))
            chunk = " ".join(words[start:end]).strip()
            if chunk:
                chunks.append(chunk)
            if end == len(words):
                break
            start = max(0, end - overlap)
        return chunks

    @staticmethod
    def _keyword_score(segment: str, keywords: list[str], step: float) -> tuple[float, list[str]]:
        segment_lower = segment.lower()
        hits = [kw for kw in keywords if kw in segment_lower]
        score = min(len(hits) * step, 1.0)
        return score, hits

    @staticmethod
    def _risk_action_score(segment: str, district_risks: list[DistrictRisk]) -> tuple[float, list[str]]:
        segment_lower = segment.lower()
        score = 0.0
        hits: list[str] = []

        for item in district_risks:
            actions = ACTIONS_TO_RISK.get(item.risk_type.lower(), [])
            for action in actions:
                if action in segment_lower:
                    hits.append(action)
                    score += 0.25
        return min(score, 1.0), hits

    @staticmethod
    def _build_risk_context(district_risks: list[DistrictRisk]) -> str:
        if not district_risks:
            return "No districts detected."
        return ", ".join(
            [f"{item.district} ({item.risk_type}, {item.risk_level})" for item in district_risks]
        )

    @staticmethod
    def _pick_label(mitigation_final: float, adaptation_final: float) -> str:
        threshold = settings.classification_threshold
        if mitigation_final >= threshold and adaptation_final >= threshold:
            return "Both Mitigation and Adaptation"
        if mitigation_final >= threshold:
            return "Mitigation"
        if adaptation_final >= threshold:
            return "Adaptation"
        return "Not Climate Finance"

    @staticmethod
    def _build_summary(
        label: str,
        mitigation_final: float,
        adaptation_final: float,
        sector_result: SectorFilterResult,
        district_risks: list[DistrictRisk],
    ) -> str:
        district_part = (
            "Detected districts: " + ", ".join([d.district for d in district_risks])
            if district_risks
            else "No district-risk signal detected."
        )
        return (
            f"Predicted label: {label}. "
            f"Mitigation score: {mitigation_final}, adaptation score: {adaptation_final}. "
            f"Sector filter note: {sector_result.reason} "
            f"{district_part}"
        )

    @staticmethod
    def _build_suggestions(label: str, engine: str) -> list[str]:
        base = [
            f"Current classification engine: {engine}.",
            "Review top matching segments and confirm if business activity is clearly described.",
            "Capture explicit climate outcomes (emission reduction, resilience improvement) in process notes.",
        ]
        if label == "Not Climate Finance":
            base.append("Add climate-intent language and measurable indicators before re-running.")
        else:
            base.append("Store this classification with reviewer feedback for future model tuning.")
        return base

