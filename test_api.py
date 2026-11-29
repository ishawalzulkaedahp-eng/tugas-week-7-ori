"""Pengujian otomatis (kompatibel pytest & unittest)."""
import math
import unittest

from app import create_app
from app.ml.validator import ValidationError, validasi

OK = {"rata_rapor": 88.0, "skor_tes": 75.0, "jumlah_prestasi": 2, "skor_wawancara": 80.0}


class TestValidator(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(validasi(OK)["jumlah_prestasi"], 2)

    def test_field_hilang(self):
        with self.assertRaises(ValidationError):
            validasi({"rata_rapor": 80})

    def test_rentang(self):
        with self.assertRaises(ValidationError):
            validasi({**OK, "skor_tes": 101})

    def test_bool_nan_inf(self):
        for v in (True, float("nan"), math.inf):
            with self.assertRaises(ValidationError):
                validasi({**OK, "skor_tes": v})

    def test_atribut_sensitif_ditolak(self):
        with self.assertRaises(ValidationError):
            validasi({**OK, "agama": "x"})


class TestApi(unittest.TestCase):
    def setUp(self):
        self.c = create_app({"TESTING": True, "API_KEY": ""}).test_client()

    def test_health(self):
        self.assertEqual(self.c.get("/health").status_code, 200)

    def test_predict(self):
        r = self.c.post("/api/predict", json=OK)
        self.assertEqual(r.status_code, 200)
        self.assertIn(r.json["prediksi"], (0, 1))
        self.assertIn("catatan", r.json)

    def test_predict_400(self):
        self.assertEqual(self.c.post("/api/predict", json={"x": 1}).status_code, 400)

    def test_batch_atomik(self):
        r = self.c.post("/api/predict/batch", json={"items": [OK, {**OK, "skor_tes": -5}]})
        self.assertEqual(r.status_code, 400)

    def test_batch_ok_dan_batas(self):
        self.assertEqual(self.c.post("/api/predict/batch", json={"items": [OK] * 3}).json["jumlah"], 3)
        self.assertEqual(self.c.post("/api/predict/batch", json={"items": [OK] * 51}).status_code, 400)

    def test_api_key(self):
        c = create_app({"TESTING": True, "API_KEY": "rahasia"}).test_client()
        self.assertEqual(c.post("/api/predict", json=OK).status_code, 401)
        self.assertEqual(c.post("/api/predict", json=OK, headers={"X-API-Key": "rahasia"}).status_code, 200)
        self.assertEqual(c.get("/health").status_code, 200)


if __name__ == "__main__":
    unittest.main()
