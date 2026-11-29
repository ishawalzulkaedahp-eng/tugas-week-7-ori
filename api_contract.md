# Kontrak REST API — Prediksi Lolos Seleksi

Base URL lokal: `http://localhost:5002`. Semua body/respons berformat JSON.
Jika `API_KEY` diisi di `.env`, semua endpoint **kecuali `/health`** wajib menyertakan header `X-API-Key`.

## Field Input
| Field | Tipe | Rentang |
|---|---|---|
| `rata_rapor` | number | 0.0–100.0 |
| `skor_tes` | number | 0.0–100.0 |
| `jumlah_prestasi` | integer | 0–5 |
| `skor_wawancara` | number | 0.0–100.0 |

Ditolak (400): `bool`, teks, `NaN`, `Infinity`, field hilang, field tidak dikenal, nilai di luar rentang, dan atribut sensitif (`jenis_kelamin`, `agama`, `suku`, `ras`, `daerah_asal`, `penghasilan_orang_tua`, `nama`, `nik`).

## Endpoint
| Metode | Path | Deskripsi | Status |
|---|---|---|---|
| GET | `/health` | Status layanan + nama model | 200 |
| GET | `/api/model-info` | Metadata model, threshold, hasil CV & uji | 200, 401 |
| POST | `/api/predict` | Prediksi satu calon | 200, 400, 401 |
| POST | `/api/predict/batch` | Body `{"items":[...]}`, maks. 50, atomik | 200, 400, 401 |

## Respons Prediksi
`probabilitas_lolos` (0–1), `prediksi` (1 = Lolos), `label`, `threshold`, `model_version`, `catatan` (pengingat bahwa hasil bukan keputusan otomatis).

## Kode Kesalahan
- `400` — validasi gagal; body `{"error": "<pesan>"}`.
- `401` — `X-API-Key` hilang atau salah.
