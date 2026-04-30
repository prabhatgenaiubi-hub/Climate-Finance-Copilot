from __future__ import annotations

import csv
import re

from app.config import DISTRICT_RISKS_FILE
from app.schemas import DistrictRisk


class DistrictChecker:
    def __init__(self) -> None:
        self.risk_rows = self._load_risks()

    def detect(self, text: str) -> list[DistrictRisk]:
        text_lower = text.lower()
        matched: list[DistrictRisk] = []
        seen: set[tuple[str, str]] = set()

        for row in self.risk_rows:
            district = row["district"]
            pattern = rf"\b{re.escape(district)}\b"
            if re.search(pattern, text_lower, re.IGNORECASE):
                key = (district, row["risk_type"])
                if key not in seen:
                    seen.add(key)
                    matched.append(
                        DistrictRisk(
                            district=district.title(),
                            risk_type=row["risk_type"],
                            risk_level=row["risk_level"],
                        )
                    )
        return matched

    @staticmethod
    def _load_risks() -> list[dict[str, str]]:
        if not DISTRICT_RISKS_FILE.exists():
            return []
        rows: list[dict[str, str]] = []
        with DISTRICT_RISKS_FILE.open("r", encoding="utf-8") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                district = row.get("district", "").strip().lower()
                risk_type = row.get("risk_type", "").strip().lower()
                risk_level = row.get("risk_level", "").strip().lower()
                if district and risk_type:
                    rows.append(
                        {
                            "district": district,
                            "risk_type": risk_type,
                            "risk_level": risk_level or "unknown",
                        }
                    )
        return rows

