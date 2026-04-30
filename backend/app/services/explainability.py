from __future__ import annotations

from statistics import fmean

from app.schemas import ClassificationResponse, ExplainabilityReport, SegmentScore
from app.services.ollama_client import OllamaClient


class ExplainabilityService:
    def __init__(self, ollama_client: OllamaClient) -> None:
        self.ollama = ollama_client

    async def generate(
        self, classification: ClassificationResponse, question: str | None = None
    ) -> ExplainabilityReport:
        top_segments = self._top_segments(classification.segment_scores)
        decision_logic = self._decision_logic(classification)
        score_methodology = self._score_methodology()
        key_drivers = self._key_drivers(classification, top_segments)
        narrative = await self._narrative(classification, top_segments, question)
        markdown = self._markdown_report(
            classification, decision_logic, score_methodology, key_drivers, top_segments, narrative
        )

        return ExplainabilityReport(
            title="Climate Finance Explainability Report",
            label=classification.label,
            threshold=classification.threshold,
            bsr_code=classification.bsr_code,
            final_scores={
                "mitigation": classification.mitigation_final_score,
                "adaptation": classification.adaptation_final_score,
            },
            sector_weights=classification.sector_weights,
            decision_logic=decision_logic,
            score_methodology=score_methodology,
            key_drivers=key_drivers,
            top_segments=top_segments,
            narrative=narrative,
            markdown_report=markdown,
        )

    @staticmethod
    def _top_segments(segments: list[SegmentScore], top_n: int = 4) -> list[SegmentScore]:
        ranked = sorted(
            segments,
            key=lambda s: max(s.mitigation_score, s.adaptation_score),
            reverse=True,
        )
        return ranked[:top_n]

    @staticmethod
    def _decision_logic(classification: ClassificationResponse) -> str:
        threshold = classification.threshold
        mit = classification.mitigation_final_score
        adapt = classification.adaptation_final_score
        return (
            f"Decision rule: if mitigation >= {threshold} and adaptation >= {threshold}, "
            f"label is Both Mitigation and Adaptation. If only one score crosses threshold, "
            f"that category is assigned; otherwise Not Climate Finance. "
            f"Observed scores -> mitigation: {mit}, adaptation: {adapt}."
        )

    @staticmethod
    def _score_methodology() -> list[str]:
        return [
            "ML-heavy mode (default): mitigation = 0.35*keyword + 0.20*RAG + 0.45*ML.",
            "ML-heavy mode (default): adaptation = 0.30*keyword + 0.15*RAG + 0.20*risk-action + 0.35*ML.",
            "Alternative modes can use LLM-only or ML+LLM hybrid segment scoring.",
            "Final mitigation/adaptation score = average segment score * 2.2 * sector weight.",
        ]

    @staticmethod
    def _key_drivers(
        classification: ClassificationResponse, top_segments: list[SegmentScore]
    ) -> list[str]:
        all_keywords = sorted(
            {
                kw
                for seg in top_segments
                for kw in seg.keyword_hits
            }
        )
        all_risk_actions = sorted(
            {
                action
                for seg in top_segments
                for action in seg.risk_action_hits
            }
        )
        avg_rag = fmean([s.rag_score for s in classification.segment_scores]) if classification.segment_scores else 0.0
        avg_llm_mit = (
            fmean([s.llm_mitigation_score for s in classification.segment_scores])
            if classification.segment_scores
            else 0.0
        )
        avg_llm_adapt = (
            fmean([s.llm_adaptation_score for s in classification.segment_scores])
            if classification.segment_scores
            else 0.0
        )
        avg_ml = (
            fmean([s.ml_climate_score for s in classification.segment_scores])
            if classification.segment_scores
            else 0.0
        )
        return [
            f"Sector weights applied -> mitigation: {classification.sector_weights.get('mitigation', 0.0)}, adaptation: {classification.sector_weights.get('adaptation', 0.0)}.",
            f"Average retrieval (RAG) relevance score across segments: {avg_rag:.3f}.",
            f"Average ML climate relevance score across segments: {avg_ml:.3f}.",
            f"Average LLM relevance scores -> mitigation: {avg_llm_mit:.3f}, adaptation: {avg_llm_adapt:.3f}.",
            f"Top detected climate keywords: {', '.join(all_keywords) if all_keywords else 'None'}.",
            f"Top risk-action matches: {', '.join(all_risk_actions) if all_risk_actions else 'None'}.",
            f"District risk signals detected: {len(classification.districts)} district-risk entries.",
        ]

    async def _narrative(
        self,
        classification: ClassificationResponse,
        top_segments: list[SegmentScore],
        question: str | None,
    ) -> str:
        prompt = [
            "Generate a concise compliance-ready explanation for why this document was classified.",
            f"Label: {classification.label}",
            f"Final mitigation score: {classification.mitigation_final_score}",
            f"Final adaptation score: {classification.adaptation_final_score}",
            f"Threshold: {classification.threshold}",
            f"Sector weights: {classification.sector_weights}",
            f"BSR code: {classification.bsr_code}",
            f"Top segments count: {len(top_segments)}",
            "Use score-driven reasoning and avoid generic text.",
        ]
        if question:
            prompt.append(f"Analyst focus question: {question}")

        context = "\n".join(prompt)
        try:
            return await self.ollama.chat(
                question=(
                    "Write a short explainability note in 5-7 bullet points for internal audit."
                ),
                context=context,
            )
        except Exception:
            return (
                "Model classified the document using weighted segment signals from keyword matches, "
                "retrieval similarity, ML/LLM relevance, and risk-action evidence, then applied sector weights "
                "and threshold logic to determine the final category."
            )

    @staticmethod
    def _markdown_report(
        classification: ClassificationResponse,
        decision_logic: str,
        score_methodology: list[str],
        key_drivers: list[str],
        top_segments: list[SegmentScore],
        narrative: str,
    ) -> str:
        lines: list[str] = [
            "# Climate Finance Explainability Report",
            "",
            f"- **Final Label:** {classification.label}",
            f"- **Mitigation Final Score:** {classification.mitigation_final_score}",
            f"- **Adaptation Final Score:** {classification.adaptation_final_score}",
            f"- **Threshold:** {classification.threshold}",
            f"- **BSR Code:** {classification.bsr_code or 'Not detected'}",
            "",
            "## Decision Logic",
            decision_logic,
            "",
            "## Scoring Methodology",
        ]
        lines.extend([f"- {item}" for item in score_methodology])
        lines.extend(["", "## Key Drivers"])
        lines.extend([f"- {item}" for item in key_drivers])
        lines.extend(["", "## Top Segment Evidence"])
        if top_segments:
            for seg in top_segments:
                lines.extend(
                    [
                        f"- Segment {seg.segment_index}:",
                        f"  - Keyword mitigation/adaptation: {seg.keyword_mitigation_score}/{seg.keyword_adaptation_score}",
                        f"  - Risk-action score: {seg.risk_action_score}",
                        f"  - ML climate score: {seg.ml_climate_score}",
                        f"  - Mitigation score: {seg.mitigation_score}",
                        f"  - Adaptation score: {seg.adaptation_score}",
                        f"  - RAG score: {seg.rag_score}",
                        f"  - LLM mitigation/adaptation: {seg.llm_mitigation_score}/{seg.llm_adaptation_score}",
                        f"  - Keyword hits: {', '.join(seg.keyword_hits) if seg.keyword_hits else 'None'}",
                        f"  - Risk-action hits: {', '.join(seg.risk_action_hits) if seg.risk_action_hits else 'None'}",
                        f"  - Explanation: {seg.explanation}",
                    ]
                )
        else:
            lines.append("- No segment evidence available.")
        lines.extend(["", "## Narrative", narrative])
        return "\n".join(lines)
