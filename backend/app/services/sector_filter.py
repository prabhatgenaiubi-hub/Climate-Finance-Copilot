from __future__ import annotations

import csv
import re
from dataclasses import dataclass

from app.config import SECTOR_MAPPING_FILE


@dataclass
class SectorFilterResult:
    bsr_code: str | None
    mitigation_weight: float
    adaptation_weight: float
    should_skip: bool
    reason: str


class SectorFilter:
    def __init__(self) -> None:
        self.mapping = self._load_mapping()

    def apply(self, text: str) -> SectorFilterResult:
        bsr_code = self._detect_bsr_code(text)
        if not bsr_code:
            return SectorFilterResult(
                bsr_code=None,
                mitigation_weight=1.0,
                adaptation_weight=1.0,
                should_skip=False,
                reason="BSR code not found. Using neutral weights.",
            )

        row = self.mapping.get(bsr_code)
        if not row:
            return SectorFilterResult(
                bsr_code=bsr_code,
                mitigation_weight=1.0,
                adaptation_weight=1.0,
                should_skip=False,
                reason="BSR code not present in mapping. Using neutral weights.",
            )

        mitigation_weight = float(row["mitigation_weight"])
        adaptation_weight = float(row["adaptation_weight"])
        not_climate = str(row.get("not_climate_finance", "0")).strip() in {"1", "true", "yes"}

        should_skip = not_climate or (mitigation_weight <= 0 and adaptation_weight <= 0)
        reason = (
            "Early exit from sector filter: sector marked as not-climate-finance."
            if should_skip
            else "Sector mapping matched."
        )
        return SectorFilterResult(
            bsr_code=bsr_code,
            mitigation_weight=mitigation_weight,
            adaptation_weight=adaptation_weight,
            should_skip=should_skip,
            reason=reason,
        )

    @staticmethod
    def _detect_bsr_code(text: str) -> str | None:
        patterns = [
            r"\bBSR(?:\s*CODE)?\s*[:\-]?\s*([0-9]{3,6})\b",
            r"\bSECTOR(?:\s*CODE)?\s*[:\-]?\s*([0-9]{3,6})\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        return None

    @staticmethod
    def _load_mapping() -> dict[str, dict[str, str]]:
        if not SECTOR_MAPPING_FILE.exists():
            return {}
        data: dict[str, dict[str, str]] = {}
        with SECTOR_MAPPING_FILE.open("r", encoding="utf-8") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                code = row.get("bsr_code", "").strip()
                if code:
                    data[code] = row
        return data

