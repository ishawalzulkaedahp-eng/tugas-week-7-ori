"""Validasi input ketat untuk prediksi seleksi penerimaan."""
import math

# nama fitur -> (tipe, minimum, maksimum)
SKEMA = {
    "rata_rapor": (float, 0.0, 100.0),
    "skor_tes": (float, 0.0, 100.0),
    "jumlah_prestasi": (int, 0, 5),
    "skor_wawancara": (float, 0.0, 100.0),
}
# Atribut sensitif yang ditolak eksplisit (anti-diskriminasi)
DILARANG = {"jenis_kelamin", "agama", "suku", "ras", "daerah_asal", "penghasilan_orang_tua", "nama", "nik"}


class ValidationError(ValueError):
    pass


def validasi(payload):
    if not isinstance(payload, dict):
        raise ValidationError("Body harus berupa objek JSON.")
    terlarang = DILARANG & set(payload)
    if terlarang:
        raise ValidationError(f"Atribut sensitif tidak diizinkan: {sorted(terlarang)}")
    kurang = [k for k in SKEMA if k not in payload]
    if kurang:
        raise ValidationError(f"Field wajib hilang: {kurang}")
    tak_dikenal = [k for k in payload if k not in SKEMA]
    if tak_dikenal:
        raise ValidationError(f"Field tidak dikenal: {tak_dikenal}")

    bersih = {}
    for nama, (tipe, lo, hi) in SKEMA.items():
        v = payload[nama]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValidationError(f"'{nama}' harus berupa angka (bukan bool/teks).")
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            raise ValidationError(f"'{nama}' tidak boleh NaN/Infinity.")
        if tipe is int and (isinstance(v, float) and not v.is_integer()):
            raise ValidationError(f"'{nama}' harus bilangan bulat.")
        if not lo <= v <= hi:
            raise ValidationError(f"'{nama}' harus dalam rentang {lo}..{hi}.")
        bersih[nama] = tipe(v)
    return bersih
