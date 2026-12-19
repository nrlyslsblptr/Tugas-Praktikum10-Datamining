"""
Tugas Praktikum 6 - Serialisasi Model Regresi
Dataset : Szeged Weather (Kaggle - budincsevity/szeged-weather)
Target  : Temperature (C)

Skrip ini melatih beberapa model regresi, mengevaluasinya, lalu menyimpan
model terbaik BESERTA seluruh preprocessing-nya sebagai satu Pipeline
menggunakan joblib.

Jalankan:  python train_model.py
Output  :  model/weather_temp_pipeline.joblib
           model/metadata.json
           model/metrics_comparison.csv
"""

from __future__ import annotations

import json
import platform
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Konfigurasi
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "weatherHistory.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "weather_temp_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"
COMPARISON_PATH = MODEL_DIR / "metrics_comparison.csv"

TARGET = "Temperature (C)"

# 6 atribut yang dipakai saat pemodelan (4 numerik + 2 kategorikal)
NUMERIC_FEATURES = [
    "Humidity",
    "Wind Speed (km/h)",
    "Visibility (km)",
    "Pressure (millibars)",
]
CATEGORICAL_FEATURES = [
    "Summary",
    "Precip Type",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RANDOM_STATE = 42
TEST_SIZE = 0.2


# --------------------------------------------------------------------------- #
# 1. Load & cleaning
# --------------------------------------------------------------------------- #
def load_data(path: Path) -> pd.DataFrame:
    """Membaca dataset mentah dan membersihkan anomali sederhana."""
    df = pd.read_csv(path)

    # Kolom 'Loud Cover' seluruhnya bernilai 0 -> tidak informatif, dibuang.
    if "Loud Cover" in df.columns:
        df = df.drop(columns=["Loud Cover"])

    # 'Daily Summary' adalah teks bebas per hari, tidak dipakai sebagai fitur.
    if "Daily Summary" in df.columns:
        df = df.drop(columns=["Daily Summary"])

    # 'Formatted Date' tidak dipakai sebagai fitur (menghindari kebocoran waktu).
    if "Formatted Date" in df.columns:
        df = df.drop(columns=["Formatted Date"])

    # Pressure 0 adalah placeholder sensor error -> jadikan NaN agar diimputasi.
    df.loc[df["Pressure (millibars)"] <= 0, "Pressure (millibars)"] = np.nan

    # Precip Type kosong -> diberi label sendiri supaya tidak hilang saat encoding.
    df["Precip Type"] = df["Precip Type"].fillna("unknown")

    # Buang baris yang target-nya kosong (jaga-jaga).
    df = df.dropna(subset=[TARGET])

    return df


# --------------------------------------------------------------------------- #
# 2. Preprocessing + model
# --------------------------------------------------------------------------- #
def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def candidate_models() -> dict[str, object]:
    return {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.08,
            random_state=RANDOM_STATE,
        ),
    }


def evaluate(y_true, y_pred) -> dict[str, float]:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


# --------------------------------------------------------------------------- #
# 3. Main
# --------------------------------------------------------------------------- #
def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("TUGAS PRAKTIKUM 6 - SERIALISASI MODEL REGRESI (SZEGED WEATHER)")
    print("=" * 70)

    df = load_data(DATA_PATH)
    print(f"\n[1] Dataset  : {DATA_PATH.name}")
    print(f"    Shape    : {df.shape[0]:,} baris x {df.shape[1]} kolom")
    print(f"    Target   : {TARGET}")
    print(f"    Fitur    : {FEATURES}")

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"    Split    : train={len(X_train):,} | test={len(X_test):,}")

    # ------------------------------------------------------------------ #
    # Latih & evaluasi semua kandidat
    # ------------------------------------------------------------------ #
    print("\n[2] Evaluasi kandidat model")
    print(f"    {'Model':<32}{'RMSE':>10}{'MAE':>10}{'R2':>10}")
    print("    " + "-" * 62)

    results: list[dict] = []
    best_name, best_pipe, best_rmse = None, None, float("inf")

    for name, estimator in candidate_models().items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        metrics = evaluate(y_test, pred)

        print(
            f"    {name:<32}{metrics['RMSE']:>10.4f}"
            f"{metrics['MAE']:>10.4f}{metrics['R2']:>10.4f}"
        )

        results.append({"model": name, **metrics})

        if metrics["RMSE"] < best_rmse:
            best_rmse, best_name, best_pipe = metrics["RMSE"], name, pipe

    # Simpan tabel perbandingan
    comparison = pd.DataFrame(results).sort_values("RMSE")
    comparison.to_csv(COMPARISON_PATH, index=False)

    print(f"\n    >> Model terbaik: {best_name} (RMSE={best_rmse:.4f})")

    # ------------------------------------------------------------------ #
    # Serialisasi pipeline terbaik
    # ------------------------------------------------------------------ #
    joblib.dump(best_pipe, MODEL_PATH)
    size_kb = MODEL_PATH.stat().st_size / 1024
    print(f"\n[3] Pipeline disimpan -> {MODEL_PATH.relative_to(BASE_DIR)} ({size_kb:,.1f} KB)")

    # ------------------------------------------------------------------ #
    # Metadata (versi library + info model)
    # ------------------------------------------------------------------ #
    best_metrics = next(r for r in results if r["model"] == best_name)

    metadata = {
        "project": "Tugas Praktikum 6 - Aplikasi Streamlit Prediksi Suhu (Szeged Weather)",
        "dataset": {
            "name": "Szeged Weather 2006-2016",
            "source": "https://www.kaggle.com/datasets/budincsevity/szeged-weather",
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
        },
        "target": TARGET,
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "all": FEATURES,
        },
        "model": {
            "best_algorithm": best_name,
            "best_metrics": best_metrics,
            "all_candidates": results,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
        },
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "category_options": {
            "Summary": sorted(df["Summary"].dropna().unique().tolist()),
            "Precip Type": sorted(df["Precip Type"].dropna().unique().tolist()),
        },
        "feature_ranges": {
            col: {
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "mean": float(df[col].mean()),
                "median": float(df[col].median()),
            }
            for col in NUMERIC_FEATURES
        },
        "target_stats": {
            "min": float(y.min()),
            "max": float(y.max()),
            "mean": float(y.mean()),
            "std": float(y.std()),
        },
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"    Metadata disimpan -> {METADATA_PATH.relative_to(BASE_DIR)}")

    # ------------------------------------------------------------------ #
    # Verifikasi cepat: pipeline harus bisa di-load & memprediksi
    # ------------------------------------------------------------------ #
    reloaded = joblib.load(MODEL_PATH)
    sample = X_test.head(3)
    print("\n[4] Verifikasi pipeline hasil serialisasi")
    print(f"    Prediksi  : {np.round(reloaded.predict(sample), 3)}")
    print(f"    Aktual    : {np.round(y_test.head(3).to_numpy(), 3)}")

    print("\n[5] Versi library")
    for lib, ver in metadata["library_versions"].items():
        print(f"    {lib:<16} {ver}")

    print("\n" + "=" * 70)
    print("SELESAI. Jalankan aplikasi:  streamlit run app.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
