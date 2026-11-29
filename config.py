import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]


class Config:
    API_KEY = os.getenv("API_KEY", "")
    MODEL_PATH = os.getenv("MODEL_PATH", str(BASE / "models" / "model_seleksi.joblib"))
    META_PATH = os.getenv("META_PATH", str(BASE / "models" / "model_metadata.json"))
    MAX_BATCH = int(os.getenv("MAX_BATCH", "50"))
    PORT = int(os.getenv("PORT", "5002"))
