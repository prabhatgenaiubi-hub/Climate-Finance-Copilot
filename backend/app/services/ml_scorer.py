from __future__ import annotations

import re
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import BASE_DIR, settings


class ClimateMLScorer:
    """
    Segment-level climate finance scorer using a sequence-classification transformer.

    Expected label mapping:
    - 0 -> Not climate finance
    - 1 -> Climate finance
    """

    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.model_source = ""
        self.available = False
        self._load()

    def score(self, text: str) -> tuple[float, str]:
        if not text.strip():
            return 0.0, "Empty segment."
        if not self.available:
            fallback = self._fallback_climate_score(text)
            return fallback, (
                f"ML checkpoint unavailable. Used deterministic fallback climate relevance={fallback:.3f}. "
                "Train/load the fine-tuned model to enable full ML-based scoring."
            )

        encoded = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.no_grad():
            output = self.model(**encoded)
            probs = torch.softmax(output.logits, dim=-1).cpu().numpy()[0]
        climate_prob = float(probs[1] if len(probs) > 1 else probs[0])
        explanation = (
            f"ML climate relevance probability={climate_prob:.3f} "
            f"(source={self.model_source})."
        )
        return climate_prob, explanation

    def _load(self) -> None:
        configured = settings.ml_model_path.strip()
        preferred_path = self._resolve_model_path(configured)

        # 1) Local checkpoint directory
        if preferred_path.exists():
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(str(preferred_path))
                self.model = AutoModelForSequenceClassification.from_pretrained(str(preferred_path))
                self.model.eval()
                self.model_source = str(preferred_path)
                self.available = True
                return
            except Exception:
                self.available = False

        # 2) Explicit remote fine-tuned model id (if user sets ML_MODEL_PATH to a HF repo id)
        if "/" in configured and not preferred_path.exists():
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(configured)
                self.model = AutoModelForSequenceClassification.from_pretrained(configured)
                self.model.eval()
                self.model_source = configured
                self.available = True
                return
            except Exception:
                self.available = False

        # 3) No usable trained checkpoint
        self.available = False
        self.model = None
        self.tokenizer = None
        self.model_source = "unavailable"

    @staticmethod
    def _fallback_climate_score(text: str) -> float:
        """
        Deterministic fallback signal when no trained checkpoint is available.
        This avoids flat 0.50 scores across all segments while staying explainable.
        """
        segment = text.lower()

        mitigation_terms = [
            "solar",
            "wind",
            "renewable",
            "energy efficiency",
            "electric vehicle",
            "decarbonization",
            "green hydrogen",
            "battery storage",
        ]
        adaptation_terms = [
            "climate resilience",
            "resilience",
            "flood",
            "drought",
            "cyclone",
            "landslide",
            "water conservation",
            "drainage",
            "embankment",
            "heat action plan",
        ]
        impact_terms = [
            "emission",
            "co2",
            "carbon",
            "ghg",
            "tco2",
            "tco2e",
            "clean energy",
            "sustainable",
        ]
        finance_terms = [
            "loan",
            "capex",
            "project",
            "investment",
            "financing",
            "credit",
            "term loan",
        ]

        def term_hits(terms: list[str]) -> int:
            count = 0
            for term in terms:
                if " " in term:
                    if term in segment:
                        count += 1
                else:
                    if re.search(rf"\b{re.escape(term)}\b", segment):
                        count += 1
            return count

        mitigation_hits = term_hits(mitigation_terms)
        adaptation_hits = term_hits(adaptation_terms)
        impact_hits = term_hits(impact_terms)
        finance_hits = term_hits(finance_terms)

        measurement_signal = bool(
            re.search(
                r"\b\d+(\.\d+)?\s*(mw|kw|kwh|mwh|tco2|tco2e|mtco2e|%|hectare|hectares)\b",
                segment,
            )
        )

        score = (
            0.08
            + 0.11 * mitigation_hits
            + 0.09 * adaptation_hits
            + 0.06 * impact_hits
        )
        if (mitigation_hits + adaptation_hits + impact_hits) > 0 and finance_hits > 0:
            score += 0.05
        if measurement_signal:
            score += 0.05
        if (mitigation_hits + adaptation_hits + impact_hits) == 0:
            score = min(score, 0.24)

        return max(0.05, min(score, 0.95))

    @staticmethod
    def _resolve_model_path(value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return BASE_DIR / path
