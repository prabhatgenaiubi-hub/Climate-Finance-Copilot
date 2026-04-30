from pydantic import BaseModel, Field


class DistrictRisk(BaseModel):
    district: str
    risk_type: str
    risk_level: str


class SegmentScore(BaseModel):
    segment_index: int
    keyword_mitigation_score: float = 0.0
    keyword_adaptation_score: float = 0.0
    risk_action_score: float = 0.0
    ml_climate_score: float = 0.0
    mitigation_score: float
    adaptation_score: float
    rag_score: float
    llm_mitigation_score: float
    llm_adaptation_score: float
    keyword_hits: list[str] = Field(default_factory=list)
    risk_action_hits: list[str] = Field(default_factory=list)
    explanation: str


class ClassificationResponse(BaseModel):
    label: str
    mitigation_final_score: float
    adaptation_final_score: float
    threshold: float
    bsr_code: str | None = None
    sector_weights: dict[str, float] = Field(default_factory=dict)
    districts: list[DistrictRisk] = Field(default_factory=list)
    segment_scores: list[SegmentScore] = Field(default_factory=list)
    summary: str
    suggestions: list[str] = Field(default_factory=list)


class ChatRequest(BaseModel):
    question: str
    context: str | None = None


class ChatResponse(BaseModel):
    answer: str


class ExplainabilityRequest(BaseModel):
    classification: ClassificationResponse
    question: str | None = None


class ExplainabilityReport(BaseModel):
    title: str
    label: str
    threshold: float
    bsr_code: str | None = None
    final_scores: dict[str, float] = Field(default_factory=dict)
    sector_weights: dict[str, float] = Field(default_factory=dict)
    decision_logic: str
    score_methodology: list[str] = Field(default_factory=list)
    key_drivers: list[str] = Field(default_factory=list)
    top_segments: list[SegmentScore] = Field(default_factory=list)
    narrative: str
    markdown_report: str
