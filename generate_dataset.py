"""Generator dataset SINTETIS seleksi penerimaan mahasiswa (reproduktif, random_state=42).

Tidak ada data pribadi nyata. Atribut sensitif (jenis kelamin, agama, suku,
daerah asal, penghasilan orang tua) SENGAJA tidak dimasukkan sebagai fitur.
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
N = 560
OUT = Path(__file__).resolve().parents[1] / "data" / "dataset_seleksi.csv"


def generate(n: int = N, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rata_rapor = np.clip(rng.normal(82, 6.5, n), 65, 100).round(2)
    skor_tes = np.clip(rng.normal(60, 15, n), 0, 100).round(1)
    jumlah_prestasi = np.clip(rng.poisson(1.1, n), 0, 5).astype(int)
    skor_wawancara = np.clip(0.25 * skor_tes + rng.normal(48, 12, n), 0, 100).round(1)

    # Skor laten (kombinasi terbobot + derau) -> peluang lolos via sigmoid
    z = (
        0.11 * (rata_rapor - 82)
        + 0.12 * (skor_tes - 60)
        + 0.80 * (jumlah_prestasi - 1.1)
        + 0.06 * (skor_wawancara - 60)
        - 0.55
    )
    p = 1 / (1 + np.exp(-z))
    lolos = (rng.random(n) < p).astype(int)

    return pd.DataFrame({
        "rata_rapor": rata_rapor,
        "skor_tes": skor_tes,
        "jumlah_prestasi": jumlah_prestasi,
        "skor_wawancara": skor_wawancara,
        "lolos": lolos,
    })


if __name__ == "__main__":
    df = generate()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    vc = df["lolos"].value_counts().sort_index()
    print(f"Dataset disimpan: {OUT}  ({len(df)} baris)")
    print(f"0 Tidak Lolos = {vc[0]} ({vc[0]/len(df):.2%}) | 1 Lolos = {vc[1]} ({vc[1]/len(df):.2%})")
