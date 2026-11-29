"""Latih & evaluasi 4 model (Stratified 5-Fold CV + GridSearchCV), pilih ambang batas
dari probabilitas out-of-fold (OOF) data latih, lalu uji sekali pada hold-out test set.

Kelas positif (1) = LOLOS seleksi, kelas negatif (0) = TIDAK LOLOS.
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
SEED = 42
FITUR = ["rata_rapor", "skor_tes", "jumlah_prestasi", "skor_wawancara"]
TARGET = "lolos"
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def metrik(y, pred):
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
    }


def main():
    df = pd.read_csv(ROOT / "data" / "dataset_seleksi.csv")
    X, y = df[FITUR].values, df[TARGET].values

    # 1) Split SEBELUM preprocessing (hindari data leakage)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # 2) Empat model (scaler di dalam Pipeline -> hanya belajar dari data latih tiap fold)
    kandidat = {
        "Baseline (Dummy most_frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
        "MLPClassifier (Tuned)": GridSearchCV(
            make_pipeline(StandardScaler(), MLPClassifier(max_iter=3000, random_state=SEED)),
            {"mlpclassifier__hidden_layer_sizes": [(4,), (8,), (16,), (8, 4)],
             "mlpclassifier__alpha": [1e-4, 1e-2, 1e-1]},
            cv=cv, scoring="f1", n_jobs=-1),
        "Random Forest (Tuned)": GridSearchCV(
            RandomForestClassifier(random_state=SEED),
            {"n_estimators": [100, 200], "max_depth": [3, 5, None], "min_samples_leaf": [1, 5]},
            cv=cv, scoring="f1", n_jobs=-1),
    }

    hasil_cv, terbaik = {}, {}
    for nama, est in kandidat.items():
        if isinstance(est, GridSearchCV):
            est.fit(X_tr, y_tr)
            terbaik[nama] = est.best_params_
            est = est.best_estimator_
        skor = cross_validate(est, X_tr, y_tr, cv=cv, scoring=SCORING)
        hasil_cv[nama] = {m: (skor[f"test_{m}"].mean(), skor[f"test_{m}"].std()) for m in SCORING}
        kandidat[nama] = est

    # 3) Model terbaik (non-baseline) menurut F1 rata-rata CV
    nama_terbaik = max((n for n in hasil_cv if not n.startswith("Baseline")),
                       key=lambda n: hasil_cv[n]["f1"][0])
    model = kandidat[nama_terbaik]

    # 4) Ambang batas dari probabilitas OOF data latih (tanpa menyentuh data uji)
    oof = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    grid = np.round(np.arange(0.20, 0.801, 0.05), 2)
    kurva = [{"threshold": float(t), **metrik(y_tr, (oof >= t).astype(int))} for t in grid]
    # aturan: recall tertinggi dengan precision OOF >= 0.70; jika tak ada, F1 tertinggi
    layak = [k for k in kurva if k["precision"] >= 0.70]
    pilih = max(layak, key=lambda k: (k["recall"], k["f1"])) if layak else max(kurva, key=lambda k: k["f1"])
    thr = pilih["threshold"]

    # 5) Evaluasi hold-out SEKALI pada data uji
    model.fit(X_tr, y_tr)
    proba_te = model.predict_proba(X_te)[:, 1]
    pred_def, pred_opt = (proba_te >= 0.5).astype(int), (proba_te >= thr).astype(int)
    auc = roc_auc_score(y_te, proba_te)
    cm_def = confusion_matrix(y_te, pred_def, labels=[0, 1])
    cm_opt = confusion_matrix(y_te, pred_opt, labels=[0, 1])
    pred_base = kandidat["Baseline (Dummy most_frequent)"].fit(X_tr, y_tr).predict(X_te)

    # 6) Simpan artefak
    (ROOT / "models").mkdir(exist_ok=True); (ROOT / "outputs").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "model_seleksi.joblib")
    meta = {
        "model": nama_terbaik, "versi": "1.0.0", "fitur": FITUR, "kelas_positif": "1 = Lolos",
        "threshold": thr, "best_params": {k: str(v) for k, v in terbaik.get(nama_terbaik, {}).items()},
        "random_state": SEED, "n_total": int(len(df)), "n_latih": int(len(y_tr)), "n_uji": int(len(y_te)),
        "cv": {n: {m: round(v[0], 4) for m, v in d.items()} for n, d in hasil_cv.items()},
        "uji_threshold_optimal": {**{k: round(v, 4) for k, v in metrik(y_te, pred_opt).items()}, "roc_auc": round(auc, 4)},
    }
    (ROOT / "models" / "model_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    # 7) Plot
    nm = list(hasil_cv)
    warna = ["#94a3b8", "#0284c7", "#2d6a4f", "#d97706"]
    fig, ax = plt.subplots(figsize=(10, 5.5)); w = 0.2
    for i, n in enumerate(nm):
        v = [hasil_cv[n][m][0] * 100 for m in ["accuracy", "precision", "recall", "f1"]]
        b = ax.bar(np.arange(4) + (i - 1.5) * w, v, w, label=n, color=warna[i])
        for r, val in zip(b, v): ax.text(r.get_x() + r.get_width() / 2, val + 1, f"{val:.1f}%", ha="center", fontsize=7, fontweight="bold")
    ax.set_xticks(range(4)); ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1-score"])
    ax.set_ylim(0, 115); ax.set_ylabel("Skor Rata-rata 5-Fold CV (%)"); ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Perbandingan 4 Model (Stratified 5-Fold CV) - Seleksi Penerimaan", fontweight="bold")
    plt.tight_layout(); plt.savefig(ROOT / "outputs" / "perbandingan_model.png", dpi=130); plt.close()

    fig, ax = plt.subplots(figsize=(9, 5))
    for k, lab, c, mk in [("precision", "Precision", "#0284c7", "o"), ("recall", "Recall", "#dc2626", "s"), ("f1", "F1-score", "#2d6a4f", "^")]:
        ax.plot(grid, [r[k] * 100 for r in kurva], marker=mk, color=c, label=lab)
    ax.axvline(thr, color="k", ls="--", label=f"Threshold terpilih = {thr:.2f}")
    ax.set_xlabel("Ambang batas keputusan"); ax.set_ylabel("Skor (%)"); ax.grid(ls="--", alpha=.4); ax.legend()
    ax.set_title(f"Analisis Decision Threshold (OOF Latih) - {nama_terbaik}", fontweight="bold")
    plt.tight_layout(); plt.savefig(ROOT / "outputs" / "threshold_curve.png", dpi=130); plt.close()

    for cm, jud, f in [(cm_opt, f"Threshold = {thr:.2f}", "confusion_matrix.png"), (cm_def, "Threshold = 0.50", "confusion_matrix_default.png")]:
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(cm, display_labels=["Tidak Lolos (0)", "Lolos (1)"]).plot(ax=ax, cmap="Greens", values_format="d", colorbar=True)
        ax.set_title(f"Confusion Matrix - {nama_terbaik}\n(Data Uji = {len(y_te)}, {jud})", fontweight="bold", fontsize=10)
        plt.tight_layout(); plt.savefig(ROOT / "outputs" / f, dpi=130); plt.close()

    # 8) Laporan teks
    L = []
    P = L.append
    P(f"Dataset: {len(df)} baris | latih {len(y_tr)} | uji {len(y_te)} | positif(1)=Lolos")
    P("\n== Stratified 5-Fold CV (data latih) ==")
    for n, d in hasil_cv.items():
        P(f"{n:34s} " + " ".join(f"{m}={d[m][0]*100:.2f}%(+-{d[m][1]*100:.2f})" if m == 'accuracy' else f"{m}={d[m][0]*100:.2f}%" if m != 'roc_auc' else f"auc={d[m][0]:.4f}" for m in SCORING))
    P(f"\nModel terbaik: {nama_terbaik} {terbaik.get(nama_terbaik, '')}")
    P(f"Threshold terpilih (OOF): {thr}")
    for nama, pr, cm in [("Threshold 0.50", pred_def, cm_def), (f"Threshold {thr}", pred_opt, cm_opt)]:
        m = metrik(y_te, pr); tn, fp, fn, tp = cm.ravel()
        P(f"\n[Uji] {nama}: TN={tn} FP={fp} FN={fn} TP={tp} | acc={m['accuracy']*100:.2f}% prec={m['precision']*100:.2f}% rec={m['recall']*100:.2f}% f1={m['f1']*100:.2f}% auc={auc:.4f}")
    mb = metrik(y_te, pred_base)
    P(f"[Uji] Baseline: acc={mb['accuracy']*100:.2f}% prec={mb['precision']*100:.2f}% rec={mb['recall']*100:.2f}% f1={mb['f1']*100:.2f}%")
    (ROOT / "outputs" / "hasil_evaluasi.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
