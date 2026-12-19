"""
Tugas Praktikum 6 - Aplikasi Streamlit Prediksi Suhu
Dataset : Szeged Weather (Kaggle - budincsevity/szeged-weather)

Jalankan:  streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------- #
# Konfigurasi path
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "weather_temp_pipeline.joblib"
METADATA_PATH = BASE_DIR / "model" / "metadata.json"
DATA_PATH = BASE_DIR / "data" / "weatherHistory.csv"

st.set_page_config(
    page_title="Prediksi Suhu Udara - Szeged Weather",
    page_icon="🌡️",
    layout="wide",
)


# --------------------------------------------------------------------------- #
# Caching: load model & metadata
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Memuat model...")
def load_model(path: str):
    """Memuat pipeline joblib. Di-cache agar tidak dibaca berulang."""
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_metadata(path: str) -> dict:
    """Memuat metadata model (algoritma, metrik, versi library)."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner="Memuat data untuk visualisasi...")
def load_sample_data(path: str, nrows: int = 20000) -> pd.DataFrame:
    """Memuat sebagian dataset untuk keperluan visualisasi."""
    return pd.read_csv(path, nrows=nrows)


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("🌡️ Prediksi Suhu Udara — Szeged Weather")
st.markdown(
    "Aplikasi ini memprediksi **Temperature (C)** berdasarkan kondisi "
    "kelembapan, kecepatan angin, jarak pandang, tekanan udara, "
    "ringkasan cuaca, dan tipe presipitasi."
)

# --------------------------------------------------------------------------- #
# Penanganan error: file model tidak ditemukan
# --------------------------------------------------------------------------- #
if not MODEL_PATH.exists():
    st.error(
        "❌ **File model tidak ditemukan!**\n\n"
        f"Path yang dicari: `{MODEL_PATH}`\n\n"
        "**Solusi:** jalankan `python train_model.py` terlebih dahulu untuk "
        "melatih dan men-serialisasi model."
    )
    st.stop()

# --------------------------------------------------------------------------- #
# Penanganan error: model gagal di-load
# --------------------------------------------------------------------------- #
try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:  # noqa: BLE001
    st.error(
        "❌ **Gagal memuat file model.**\n\n"
        f"Detail error: `{type(exc).__name__}: {exc}`\n\n"
        "Kemungkinan penyebab: file rusak, versi `scikit-learn` tidak cocok, "
        "atau file bukan pipeline joblib yang valid."
    )
    st.stop()

# Metadata bersifat opsional - aplikasi tetap jalan tanpanya
try:
    meta = load_metadata(str(METADATA_PATH))
except Exception:  # noqa: BLE001
    meta = {}

# --------------------------------------------------------------------------- #
# Sidebar: informasi model
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("ℹ️ Informasi Model")

    best_model = meta.get("model", {}).get("best_algorithm", "—")
    st.markdown(f"**Algoritma:** `{best_model}`")

    metrics = meta.get("model", {}).get("best_metrics", {})
    if metrics:
        st.markdown("**Metrik evaluasi (data uji):**")
        col_a, col_b = st.columns(2)
        col_a.metric("R²", f"{metrics.get('R2', float('nan')):.4f}")
        col_b.metric("RMSE", f"{metrics.get('RMSE', float('nan')):.3f} °C")
        col_a.metric("MAE", f"{metrics.get('MAE', float('nan')):.3f} °C")

    st.divider()
    st.markdown("**Dataset:** Szeged Weather 2006–2016")
    st.markdown(
        "[Kaggle — budincsevity/szeged-weather]"
        "(https://www.kaggle.com/datasets/budincsevity/szeged-weather)"
    )

    ds = meta.get("dataset", {})
    if ds:
        st.caption(f"{ds.get('rows', 0):,} baris × {ds.get('columns', 0)} kolom")

    st.divider()
    st.markdown("**Versi library:**")
    for lib, ver in meta.get("library_versions", {}).items():
        st.caption(f"`{lib}` {ver}")

# --------------------------------------------------------------------------- #
# Form input (6 atribut: 4 numerik + 2 kategorikal)
# --------------------------------------------------------------------------- #
ranges = meta.get("feature_ranges", {})
opts = meta.get("category_options", {})


def _range(col: str, default_min: float, default_max: float):
    r = ranges.get(col, {})
    return r.get("min", default_min), r.get("max", default_max), r.get("median", (default_min + default_max) / 2)


hum_min, hum_max, hum_med = _range("Humidity", 0.0, 1.0)
wind_min, wind_max, wind_med = _range("Wind Speed (km/h)", 0.0, 65.0)
vis_min, vis_max, vis_med = _range("Visibility (km)", 0.0, 16.1)
pres_min, pres_max, pres_med = _range("Pressure (millibars)", 980.0, 1050.0)

summary_opts = opts.get("Summary", ["Partly Cloudy", "Mostly Cloudy", "Overcast", "Clear", "Foggy"])
precip_opts = opts.get("Precip Type", ["rain", "snow", "unknown"])

st.subheader("📝 Input Data Cuaca")

with st.form("prediction_form"):
    c1, c2 = st.columns(2)

    with c1:
        humidity = st.slider(
            "💧 Humidity (kelembapan relatif, 0–1)",
            min_value=float(hum_min),
            max_value=float(hum_max),
            value=float(round(hum_med, 2)),
            step=0.01,
        )
        wind_speed = st.slider(
            "🌬️ Wind Speed (km/h)",
            min_value=float(wind_min),
            max_value=float(wind_max),
            value=float(round(wind_med, 2)),
            step=0.1,
        )
        summary = st.selectbox("☁️ Summary (ringkasan cuaca)", summary_opts)

    with c2:
        visibility = st.slider(
            "👁️ Visibility (km)",
            min_value=float(vis_min),
            max_value=float(vis_max),
            value=float(round(vis_med, 2)),
            step=0.1,
        )
        pressure = st.slider(
            "🧭 Pressure (millibars)",
            min_value=float(pres_min),
            max_value=float(pres_max),
            value=float(round(pres_med, 2)),
            step=0.5,
        )
        precip = st.radio(
            "🌧️ Precip Type (tipe presipitasi)",
            precip_opts,
            horizontal=True,
        )

    submitted = st.form_submit_button("🔮 Prediksi Suhu", use_container_width=True)

# --------------------------------------------------------------------------- #
# Prediksi + penanganan error
# --------------------------------------------------------------------------- #
if submitted:
    input_df = pd.DataFrame(
        [
            {
                "Humidity": humidity,
                "Wind Speed (km/h)": wind_speed,
                "Visibility (km)": visibility,
                "Pressure (millibars)": pressure,
                "Summary": summary,
                "Precip Type": precip,
            }
        ]
    )

    try:
        prediction = float(model.predict(input_df)[0])
    except Exception as exc:  # noqa: BLE001
        st.error(
            "❌ **Prediksi gagal dijalankan.**\n\n"
            f"Detail error: `{type(exc).__name__}: {exc}`\n\n"
            "Periksa apakah urutan/nama kolom input sudah sesuai dengan "
            "fitur yang dipakai saat pelatihan model."
        )
    else:
        st.success("✅ Prediksi berhasil dihitung!")
        st.metric(
            label="Perkiraan Suhu Udara",
            value=f"{prediction:.2f} °C",
            delta=f"{prediction - meta.get('target_stats', {}).get('mean', prediction):+.2f} °C vs rata-rata",
        )

        with st.expander("Lihat detail input & output"):
            st.dataframe(input_df, use_container_width=True)
            st.caption(f"Nilai prediksi mentah: {prediction:.6f}")

# --------------------------------------------------------------------------- #
# Visualisasi: distribusi suhu pada dataset
# --------------------------------------------------------------------------- #
st.divider()
st.subheader("📊 Visualisasi Data")

if DATA_PATH.exists():
    try:
        sample_df = load_sample_data(str(DATA_PATH))
        col_v1, col_v2 = st.columns([2, 1])

        with col_v1:
            st.markdown("**Distribusi Temperature (C) pada dataset**")
            st.bar_chart(
                sample_df["Temperature (C)"].round().value_counts().sort_index(),
                x_label="Temperature (C)",
                y_label="Jumlah observasi",
            )

        with col_v2:
            st.markdown("**Rata-rata suhu per ringkasan cuaca**")
            top = (
                sample_df.groupby("Summary")["Temperature (C)"]
                .mean()
                .sort_values(ascending=False)
                .head(10)
            )
            st.dataframe(
                top.round(2).rename("Rata-rata °C"),
                use_container_width=True,
            )
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Visualisasi tidak dapat ditampilkan: `{type(exc).__name__}: {exc}`")
else:
    st.info("File dataset tidak ditemukan — visualisasi dilewati.")

st.caption(
    "Tugas Praktikum 6 — Serialisasi Model & Aplikasi Streamlit · "
    "Dataset Szeged Weather"
)
