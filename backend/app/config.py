from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Climate Finance GenAI"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    classification_engine: str = "ml_hybrid"
    ml_model_path: str = "models/climatefinance_distilroberta"
    ml_base_model: str = "climatebert/distilroberta-base-climate-f"
    classification_threshold: float = 1.4
    rag_top_k: int = 5
    max_chunk_words: int = 220
    chunk_overlap_words: int = 40

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FILTERED_DIR = DATA_DIR / "filtered"
VULNERABILITIES_DIR = DATA_DIR / "vulnerabilities"
DOCS_DIR = BASE_DIR / "documents"
MODELS_DIR = BASE_DIR / "models"

SECTOR_MAPPING_FILE = DATA_DIR / "sector_mapping.csv"
DISTRICT_RISKS_FILE = DATA_DIR / "district_risks.csv"
DISTRICT_RISKS_UPDATED_FILE = DATA_DIR / "district_risks.updated.csv"
if DISTRICT_RISKS_UPDATED_FILE.exists():
    DISTRICT_RISKS_FILE = DISTRICT_RISKS_UPDATED_FILE

for directory in [RAW_DIR, PROCESSED_DIR, FILTERED_DIR, VULNERABILITIES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

MODELS_DIR.mkdir(parents=True, exist_ok=True)
