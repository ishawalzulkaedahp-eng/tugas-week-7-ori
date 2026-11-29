"""Memuat pipeline .joblib + metadata sekali saat startup, lalu inferensi."""
import json
from pathlib import Path

import joblib
import numpy as np

CATATAN = ("Hasil ini hanya pendukung keputusan untuk panitia; bukan keputusan otomatis. "
           "Setiap keputusan akhir wajib ditinjau manusia.")


class Predictor:
    def __init__(self, model_path, meta_path):
        self.model = joblib.load(model_path)
        self.meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        self.fitur = self.meta["fitur"]
        self.threshold = float(self.meta["threshold"])

    def predict(self, rows):
        X = np.array([[r[f] for f in self.fitur] for r in rows], dtype=float)
        proba = self.model.predict_proba(X)[:, 1]
        return [{
            "probabilitas_lolos": round(float(p), 4),
            "prediksi": int(p >= self.threshold),
            "label": "Lolos" if p >= self.threshold else "Tidak Lolos",
            "threshold": self.threshold,
            "model_version": self.meta["versi"],
            "catatan": CATATAN,
        } for p in proba]
