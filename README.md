# Sistem Prediksi Lolos Seleksi Penerimaan Mahasiswa — Evaluasi Kinerja Model AI

![Python](https://img.shields.io/badge/Python-3.11%2B-blue) ![Flask](https://img.shields.io/badge/Flask-REST%20API-green) ![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest%20%2B%20MLP-orange) ![Tests](https://img.shields.io/badge/Tests-11%20passed-brightgreen)

Layanan *Machine Learning* terpisah (*Model as a Service*) untuk memprediksi peluang **lolos seleksi penerimaan mahasiswa baru**, dibangun sebagai **Studi Kasus (c) Modul 7 — Evaluasi Kinerja Model AI** (Praktikum Artificial Intelligence, S1 Informatika). Proyek ini menekankan *evaluasi yang benar*: pemisahan data sebelum prapemrosesan, *Stratified 5-Fold CV*, pembanding *baseline*, analisis *decision threshold*, dan interpretasi risiko FP/FN.

> **Batasan Etis & Operasional:** Dataset bersifat **sintetis** (dibangkitkan program, tanpa data pribadi nyata). Hasil prediksi hanya berperan sebagai **pendukung keputusan bagi panitia**, **bukan** dasar penolakan atau kelulusan otomatis. Setiap keputusan yang berdampak pada individu wajib ditinjau manusia. Atribut sensitif (jenis kelamin, agama, suku, daerah asal, penghasilan orang tua, nama, NIK) **tidak dipakai sebagai fitur** dan ditolak oleh validator API.

---

## 1. Fitur Utama

- **Prediksi Tunggal & Batch:** `POST /api/predict` dan `POST /api/predict/batch` (maks. 50 data, bersifat atomik: satu data tidak valid membuat seluruh permintaan ditolak).
- **Validasi Input Ketat:** menolak `bool`, `NaN`, `Infinity`, teks, field hilang/tidak dikenal, nilai di luar rentang, serta **atribut sensitif**.
- **Transparansi Model:** `GET /api/model-info` menyajikan metadata, ambang batas aktif, hasil CV, dan hasil uji; `GET /health` untuk pemantauan.
- **Catatan Etis Otomatis:** setiap respons prediksi memuat `catatan` bahwa hasil bukan keputusan otomatis.
- **Proteksi Opsional `X-API-Key`:** aktif bila variabel `API_KEY` diisi pada `.env`.
- **Evaluasi Reproduktif:** seluruh dataset, pelatihan, dan grafik dapat dibangkitkan ulang dengan `random_state=42`.

---

## 2. Arsitektur Sistem (3 Lapisan)

Pemisahan fase *pelatihan* (offline) dari fase *penyajian* (online) sesuai prinsip *decoupling* pada Modul 6:

1. **Lapisan API & Layanan:** Flask App Factory (`app/__init__.py`), Blueprint REST API (`app/routes/api.py`), validasi input (`app/ml/validator.py`), dan *API Key guard* opsional.
2. **ML Pipeline Layer:** skrip eksperimen offline (`scripts/train_and_evaluate.py`) yang menserialisasi *pipeline* terbaik ke `models/model_seleksi.joblib` beserta `models/model_metadata.json`, lalu dimuat sekali saat *startup* oleh `app/ml/predictor.py`.
3. **Lapisan Data:** dataset sintetis `data/dataset_seleksi.csv` dan artefak evaluasi di `outputs/`.

```
Klien/Panitia ──HTTP JSON──▶ API Layer (Flask, validasi 400/401)
                                  │ predict_proba()
                                  ▼
                       Model Layer (.joblib, threshold dari metadata)
                                  │
                         probabilitas + label + catatan etis ──▶ Klien
```

---

## 3. Dataset, Fitur Input, & Hasil Evaluasi Model

### 3.1 Kumpulan Data & Fitur

Dataset sintetis `data/dataset_seleksi.csv` dihasilkan secara reproduktif (`random_state=42`) sebanyak **560 baris** (`0: Tidak Lolos = 298 / 53,21%`, `1: Lolos = 262 / 46,79%`), dibagi secara terstratifikasi **sebelum** prapemrosesan: **448 data latih (80%)** dan **112 data uji (20%)**.

| Fitur | Tipe & Rentang | Deskripsi |
|---|---|---|
| `rata_rapor` | float (0.0–100.0) | Rata-rata nilai rapor calon mahasiswa |
| `skor_tes` | float (0.0–100.0) | Skor tes seleksi tertulis |
| `jumlah_prestasi` | int (0–5) | Jumlah prestasi/penghargaan terverifikasi |
| `skor_wawancara` | float (0.0–100.0) | Skor wawancara seleksi |
| **Target (`lolos`)** | Biner | **Kelas Positif (1) = Lolos**, 0 = Tidak Lolos |

**Penentuan kelas positif.** Kelas positif dipilih **Lolos (1)** karena tujuan layanan adalah mengidentifikasi calon yang layak lolos. Dengan pilihan ini:

| Aktual \ Prediksi | Prediksi 1 (Lolos) | Prediksi 0 (Tidak Lolos) |
|---|---|---|
| **Aktual 1 (Lolos)** | **TP** — calon layak terdeteksi | **FN** — calon layak terlewat |
| **Aktual 0 (Tidak Lolos)** | **FP** — salah ditandai lolos | **TN** — benar tidak lolos |

**Catatan keterbukaan.** Label dibangkitkan dari fitur melalui fungsi sigmoid ditambah derau acak. Versi pertama generator memiliki sinyal terlalu lemah (AUC uji ≈ 0,66), sehingga bobot sinyal diperkuat satu kali sebelum hasil di bawah ini diperoleh. Artinya model **mempelajari aturan generator**, bukan proses seleksi nyata; angka di bawah tidak boleh dibaca sebagai bukti kelayakan model untuk seleksi sungguhan.

### 3.2 Perbandingan 4 Model (Stratified 5-Fold CV pada Data Latih)

| Model | Akurasi (CV) | Presisi (CV) | Recall (CV) | F1 (CV) | ROC-AUC (CV) |
|---|---|---|---|---|---|
| Baseline (`Dummy most_frequent`) | 53,12% (±0,26%) | 0,00% | 0,00% | 0,00% | 0,5000 |
| Regresi Logistik | 77,00% (±2,34%) | 75,40% | 75,71% | 75,52% | 0,8669 |
| MLPClassifier (Tuned) | 77,44% (±3,38%) | 75,86% | 76,19% | 75,99% | 0,8684 |
| **Random Forest (Tuned)** | **78,78% (±4,21%)** | **78,88%** | 74,76% | **76,70%** | 0,8622 |

![Perbandingan 4 Model](outputs/perbandingan_model.png)

- **Model terpilih:** Random Forest (`n_estimators=200`, `max_depth=None`, `min_samples_leaf=1`) karena F1 rata-rata CV tertinggi.
- **Interpretasi hati-hati:** selisih antar-model tanpa *baseline* (≈1–2 poin) **lebih kecil dari simpangan baku antar-fold** (±2–4 poin). Jadi ketiga model praktis setara; tidak ada bukti kuat bahwa satu model unggul.
- **Baseline** selalu menebak "Tidak Lolos" sehingga akurasinya ≈ proporsi kelas mayoritas, tetapi presisi/recall/F1 = 0%. Ini membuktikan akurasi saja menyesatkan.
- *Pipeline* `StandardScaler` berada di dalam `Pipeline` sehingga parameter penskalaan hanya dipelajari dari data latih tiap *fold* (tanpa kebocoran data).

### 3.3 Evaluasi Hold-out Test Set (112 Baris) & Ambang Batas Keputusan

Ambang batas dipilih **hanya** dari probabilitas *out-of-fold* (OOF) data latih (data uji tidak disentuh) dengan aturan: **recall tertinggi dengan presisi OOF ≥ 0,70**. Hasilnya `threshold = 0.40`.

| Random Forest (Tuned) | Akurasi | Presisi | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Ambang Default (`0.50`) | 79,46% | 83,72% | 69,23% | **75,79%** | 0,8755 |
| Ambang Terpilih (`0.40`) | 75,00% | 72,22% | **75,00%** | 73,58% | 0,8755 |
| Baseline (selalu "Tidak Lolos") | 53,57% | 0,00% | 0,00% | 0,00% | — |

**Matriks Konfusi (Set Uji = 112, ambang 0.40):** `TN = 45`, `FP = 15`, `FN = 13`, `TP = 39`.

|  | Prediksi Lolos (1) | Prediksi Tidak Lolos (0) |
|---|---|---|
| **Aktual Lolos (1)** | TP = 39 | FN = 13 |
| **Aktual Tidak Lolos (0)** | FP = 15 | TN = 45 |

![Confusion Matrix](outputs/confusion_matrix.png)

**Dampak penurunan ambang 0.50 → 0.40 (dilaporkan apa adanya):** recall **+5,77 poin** (FN turun 16 → 13), tetapi presisi **−11,50 poin** (FP naik 7 → 15), akurasi **−4,46 poin**, dan **F1 turun 2,21 poin**. Jadi ambang 0.40 bukan "lebih baik" secara menyeluruh; ia **menukar presisi dengan recall**. Pilihan ini hanya masuk akal bila biaya FN dinilai lebih besar daripada FP (lihat 3.5).

![Analisis Threshold](outputs/threshold_curve.png)

### 3.4 Contoh Perhitungan Manual (sesuai Confusion Matrix, ambang 0.40)

Diketahui `TP = 39`, `FN = 13`, `FP = 15`, `TN = 45`, total 112.

| Metrik | Perhitungan | Hasil |
|---|---|---|
| Accuracy | (39 + 45) / 112 = 84 / 112 | 0,7500 = **75,00%** |
| Precision | 39 / (39 + 15) = 39 / 54 | 0,7222 = **72,22%** |
| Recall | 39 / (39 + 13) = 39 / 52 | 0,7500 = **75,00%** |
| F1-score | 2 × 39 / (2 × 39 + 15 + 13) = 78 / 106 | 0,7358 = **73,58%** |

Pemeriksaan silang dengan rumus harmonik: 2 × 0,7222 × 0,75 / (0,7222 + 0,75) = 1,0833 / 1,4722 = 0,7358 ✔.

Untuk ambang 0.50 (`TP=36, FN=16, FP=7, TN=53`): accuracy = 89/112 = 79,46%; precision = 36/43 = 83,72%; recall = 36/52 = 69,23%; F1 = 72/95 = 75,79%.

### 3.5 Interpretasi Risiko FP vs FN

- **False Negative (FN = 13):** calon yang sebenarnya layak lolos tetapi diprediksi "Tidak Lolos". Jika prediksi dipercaya begitu saja, calon ini dapat **tersingkir secara tidak adil** dan kerugiannya ditanggung individu. Inilah kesalahan yang paling perlu ditekan.
- **False Positive (FP = 15):** calon yang tidak layak tetapi ditandai "Lolos". Dampaknya: tambahan beban tinjauan panitia dan harapan keliru bagi calon. Karena keputusan akhir tetap oleh manusia, FP dapat dikoreksi pada tahap verifikasi; namun bila kuota sangat terbatas, FP berlebih dapat menyita kursi.
- **Kesimpulan kebijakan:** selama model hanya dipakai sebagai *penyaring awal* yang ditinjau manusia, FN lebih mahal daripada FP sehingga ambang 0.40 (recall lebih tinggi) dapat dibenarkan. Jika model dipakai sebagai pemutus kuota akhir, pertimbangan berbalik dan ambang harus ditinjau ulang bersama panitia. **Model tidak boleh menjadi satu-satunya dasar penolakan.**

### 3.6 Keterbatasan, Potensi Bias, & Ketidakpastian

1. **Data sintetis:** label dibuat dari fitur yang sama; performa nyata pada data seleksi sungguhan hampir pasti berbeda.
2. **Data uji kecil (112):** galat baku akurasi ≈ √(0,75×0,25/112) ≈ 4,1 poin, sehingga selang kepercayaan 95% sekitar ±8 poin. Selisih kecil antar-model/ambang tidak bermakna secara statistik.
3. **Satu kali pembagian data:** hasil hold-out dapat berubah pada `random_state` lain; CV dipakai untuk memantau kestabilan (simpangan baku akurasi ±2–4 poin).
4. **Potensi bias:** fitur seperti skor tes dan prestasi dapat berkorelasi dengan akses pendidikan; pada data nyata perlu audit keadilan antar-kelompok sebelum penggunaan.
5. **Pemilihan ambang batas** didasarkan pada asumsi biaya FN > FP yang perlu divalidasi oleh pemangku kepentingan.

---

## 4. Struktur Direktori

```
prediksi-lolos-seleksi/
├── app/
│   ├── __init__.py              # Flask Application Factory (create_app)
│   ├── config.py                # Konfigurasi berbasis variabel lingkungan
│   ├── ml/
│   │   ├── predictor.py         # Loader .joblib + model_metadata.json & inferensi
│   │   └── validator.py         # Validasi ketat fitur & penolakan atribut sensitif
│   └── routes/
│       └── api.py               # Blueprint REST API (/api/* & /health)
├── data/dataset_seleksi.csv     # Dataset sintetis 560 baris
├── models/
│   ├── model_seleksi.joblib     # Pipeline model terbaik terserialisasi
│   └── model_metadata.json      # Metadata versi, threshold, & metrik evaluasi
├── outputs/                     # Plot evaluasi & hasil_evaluasi.txt
├── scripts/
│   ├── generate_dataset.py      # Generator dataset reproduktif
│   └── train_and_evaluate.py    # 5-Fold CV, GridSearchCV, threshold, & plot
├── tests/test_api.py            # Pengujian otomatis (validator & API)
├── docs/api_contract.md         # Dokumentasi kontrak REST API
├── .env.example                 # Template variabel lingkungan
├── .gitignore
├── requirements.txt
└── run.py                       # Entrypoint server lokal
```

---

## 5. Instalasi & Cara Menjalankan

```bash
# 1. Instal dependensi
pip install -r requirements.txt

# 2. (Opsional) Salin konfigurasi lingkungan
cp .env.example .env

# 3. (Opsional) Bangkitkan ulang dataset & latih/evaluasi ulang model secara reproduktif
python scripts/generate_dataset.py
python scripts/train_and_evaluate.py

# 4. Jalankan server lokal (default: http://localhost:5002)
python run.py

# 5. Server produksi dengan Gunicorn (Linux/macOS)
gunicorn --bind 0.0.0.0:5002 "app:create_app()"

# 6. Jalankan seluruh pengujian otomatis (11 tes)
python -m pytest -v          # atau: python -m unittest discover -s tests -t . -v
```

---

## 6. Contoh Penggunaan REST API

Dokumentasi lengkap endpoint, validasi, autentikasi opsional, dan kode status HTTP tersedia di [`docs/api_contract.md`](docs/api_contract.md).

```bash
# Cek kesehatan layanan
curl -s http://localhost:5002/health

# Prediksi tunggal
curl -s -X POST http://localhost:5002/api/predict \
  -H "Content-Type: application/json" \
  -d '{"rata_rapor": 88.0, "skor_tes": 75.0, "jumlah_prestasi": 2, "skor_wawancara": 80.0}'

# Prediksi batch (maks. 50)
curl -s -X POST http://localhost:5002/api/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"items": [{"rata_rapor": 88, "skor_tes": 75, "jumlah_prestasi": 2, "skor_wawancara": 80}]}'

# Metadata & transparansi model
curl -s http://localhost:5002/api/model-info
```

Contoh respons `POST /api/predict`:

```json
{
  "probabilitas_lolos": 0.945,
  "prediksi": 1,
  "label": "Lolos",
  "threshold": 0.4,
  "model_version": "1.0.0",
  "catatan": "Hasil ini hanya pendukung keputusan untuk panitia; bukan keputusan otomatis. Setiap keputusan akhir wajib ditinjau manusia."
}
```

---

## 7. Kesimpulan & Refleksi

- **Metrik paling relevan:** *recall* kelas Lolos (menekan FN) dengan batas presisi minimum, dilengkapi F1 sebagai ringkasan; akurasi saja tidak cukup (baseline mencapai 53,57% tanpa mendeteksi satu pun calon lolos).
- **Manfaat dibanding baseline:** Random Forest mencapai F1 uji 73,58% (ambang 0.40) dan 75,79% (ambang 0.50) versus 0% pada baseline, tetapi hasil ini pada **data sintetis yang labelnya dibangun dari fitur yang sama**.
- **Pelajaran evaluasi:** menurunkan ambang batas menaikkan recall dengan harga presisi dan F1; pilihan ambang adalah keputusan nilai (biaya FN vs FP), bukan sekadar optimasi angka.
- **Tindak lanjut (Modul 8):** uji pada beberapa `random_state`/repeated CV, kalibrasi probabilitas, analisis kepentingan fitur, dan audit keadilan sebelum penggunaan pada data berizin.
