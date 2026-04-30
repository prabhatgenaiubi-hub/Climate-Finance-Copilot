from __future__ import annotations

import json
import re

import httpx

from app.config import settings


class OllamaClient:
    def __init__(self) -> None:
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.model = settings.ollama_model

    async def score_segment(self, segment: str, rag_context: str, risk_context: str) -> dict[str, float | str]:
        prompt = f"""
You are scoring whether a loan/process-note segment belongs to climate finance.
Return strict JSON with keys:
- mitigation_score: number in [0,1]
- adaptation_score: number in [0,1]
- confidence: number in [0,1]
- explanation: short string

Segment:
{segment}

Retrieved context:
{rag_context}

District risk context:
{risk_context}
"""
        raw = await self._generate(prompt, temperature=0.1)
        parsed = self._parse_json(raw)
        return {
            "mitigation_score": float(parsed.get("mitigation_score", 0.0)),
            "adaptation_score": float(parsed.get("adaptation_score", 0.0)),
            "confidence": float(parsed.get("confidence", 0.0)),
            "explanation": str(parsed.get("explanation", "No explanation from model.")),
        }

    async def chat(self, question: str, context: str | None = None) -> str:
        prompt = f"""
You are a climate-finance assistant for banking project teams.
Use clear, practical language and answer with actionable guidance.

Context:
{context or "No extra context provided."}

Question:
{question}
"""
        return await self._generate(prompt, temperature=0.3)

    async def _generate(self, prompt: str, temperature: float) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        timeout = httpx.Timeout(90.0, connect=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(f"{self.base_url}/api/generate", json=payload)
            response.raise_for_status()
            body = response.json()
        return str(body.get("response", "")).strip()

    @staticmethod
    def _parse_json(text: str) -> dict[str, object]:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    return {}
            return {}

