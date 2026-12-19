# Tugas Praktikum 6 — Serialisasi Model & Aplikasi Streamlit

**Prediksi Suhu Udara (Temperature) — Dataset Szeged Weather**

Aplikasi Streamlit yang memprediksi suhu udara (°C) berdasarkan kondisi cuaca,
menggunakan model regresi yang telah dilatih, dievaluasi, dan diserialisasi
sebagai satu `Pipeline` dengan `joblib`.

---

## 1. Dataset

| Keterangan | Nilai |
|---|---|
| Nama | Szeged Weather (2006–2016) |
| Sumber | [Kaggle — budincsevity/szeged-weather](https://www.kaggle.com/datasets/budincsevity/szeged-weather) |
| Jumlah baris | 96.453 |
| Jumlah kolom | 12 (mentah) |
| File | `data/weatherHistory.csv` |
| Target | `Temperature (C)` |

### Atribut yang digunakan (6 atribut)

**Numerik (4):**

| Atribut | Rentang | Satuan |
|---|---|---|
| `Humidity` | 0.00 – 1.00 | proporsi kelembapan relatif |
| `Wind Speed (km/h)` | 0.00 – 63.85 | km/jam |
| `Visibility (km)` | 0.00 – 16.10 | km |
| `Pressure (millibars)` | 980 – 1046.38 | millibar |

**Kategorikal (2):**

| Atribut | Nilai unik | Contoh |
|---|---|---|
| `Summary` | 27 | `Partly Cloudy`, `Mostly Cloudy`, `Overcast`, `Clear`, `Foggy`, … |
| `Precip Type` | 3 | `rain`, `snow`, `unknown` |

### Pembersihan data yang dilakukan

- `Loud Cover` dibuang — seluruh nilai 0, tidak informatif.
- `Daily Summary` dan `Formatted Date` dibuang — teks bebas / menghindari kebocoran waktu.
- `Pressure (millibars) <= 0` (1.288 baris placeholder sensor) → `NaN`, lalu diimputasi median.
- `Precip Type` kosong (517 baris) → dilabeli `unknown`.
- Baris dengan target kosong dibuang (jika ada).
- Outlier pada target tidak diubah — nilai ekstrem suhu (-21,8 °C s.d. 39,9 °C)
  adalah cuaca nyata dan dipertahankan.

---

## 2. Model & Serialisasi

Model terbaik disimpan **bersama seluruh preprocessing-nya** dalam satu objek
`Pipeline`, sehingga aplikasi cukup memanggil `pipeline.predict(df)` tanpa
melakukan transformasi manual.

```
Pipeline
├── preprocessor : ColumnTransformer
│   ├── num → SimpleImputer(median) → StandardScaler
│   └── cat → SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown="ignore")
└── model        : HistGradientBoostingRegressor
```

### Perbandingan kandidat model (data uji, 20% = 19.291 baris)

| Model | RMSE (°C) | MAE (°C) | R² |
|---|---|---|---|
| **HistGradientBoostingRegressor** ✅ | **4.7658** | 3.7001 | **0.7535** |
| RandomForestRegressor | 4.8206 | 3.6706 | 0.7479 |
| LinearRegression | 5.6166 | 4.5770 | 0.6577 |

**Model terpilih:** `HistGradientBoostingRegressor` (RMSE terendah, R² tertinggi).

### File hasil serialisasi

| File | Ukuran | Isi |
|---|---|---|
| `model/weather_temp_pipeline.joblib` | ~1,1 MB | Pipeline lengkap (preprocessing + model) |
| `model/metadata.json` | ~3,2 KB | Algoritma, metrik, versi library, opsi kategori, rentang fitur |
| `model/metrics_comparison.csv` | ~255 B | Tabel perbandingan semua kandidat model |

### Versi library

| Library | Versi |
|---|---|
| Python | 3.13.5 |
| scikit-learn | 1.9.1 |
| pandas | 3.0.5 |
| numpy | 2.4.4 |
| joblib | 1.6.0 |
| streamlit | 1.68.0 |

> Versi di atas juga tercatat otomatis di `model/metadata.json` pada bagian
> `library_versions` dan pada sidebar aplikasi.

---

## 3. Cara Menjalankan

### Prasyarat

```bash
pip install -r requirements.txt
```

### (Opsional) Latih ulang model

Model sudah tersedia di `model/`. Jika ingin melatih ulang:

```bash
python train_model.py
```

Skrip ini akan: memuat dataset → membersihkan data → melatih 3 kandidat model →
mengevaluasi → menyimpan pipeline terbaik + metadata + tabel perbandingan →
memverifikasi hasil serialisasi.

### Jalankan aplikasi

```bash
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`.

### Unduh dataset (jika `data/weatherHistory.csv` belum ada)

```bash
# memerlukan Kaggle API token
kaggle datasets download -d budincsevity/szeged-weather -p data --unzip
```

---

## 4. Fitur Aplikasi

- **6 input** sesuai atribut pemodelan:
  - 4 slider numerik → `Humidity`, `Wind Speed (km/h)`, `Visibility (km)`, `Pressure (millibars)`
  - 1 selectbox → `Summary`
  - 1 radio → `Precip Type`
- **`@st.cache_resource`** untuk memuat model (tidak dibaca ulang tiap interaksi)
- **`@st.cache_data`** untuk metadata dan data visualisasi
- **Validasi & penanganan error** yang informatif:
  - file model tidak ditemukan → pesan error + solusi menjalankan `train_model.py`
  - model gagal di-*load* → detail error + kemungkinan penyebab
  - prediksi gagal → detail error + saran pemeriksaan kolom input
  - file metadata/dataset hilang → aplikasi tetap berjalan (degrades gracefully)
- **Informasi model** di sidebar: algoritma, metrik evaluasi (R², RMSE, MAE),
  sumber dataset, jumlah baris, dan versi library
- **Visualisasi**: distribusi `Temperature (C)` dan rata-rata suhu per `Summary`

---

## 5. Struktur Proyek

```
TugasPraktikum_Alya/
├── app.py                          # Aplikasi Streamlit
├── train_model.py                  # Pelatihan, evaluasi & serialisasi model
├── requirements.txt                # Dependensi dengan versi terkunci
├── README.md                       # Dokumen ini
├── .gitignore
├── data/
│   └── weatherHistory.csv          # Dataset Szeged Weather
└── model/
    ├── weather_temp_pipeline.joblib
    ├── metadata.json
    └── metrics_comparison.csv
```

---

## 6. Catatan Teknis

- `OneHotEncoder(handle_unknown="ignore")` → kategori baru di luar data latih
  tidak menyebabkan error saat prediksi.
- Semua imputasi berada **di dalam** `Pipeline`, sehingga transformasi yang sama
  persis diterapkan saat inferensi (tidak ada *train/serve skew*).
- `random_state=42` dan `test_size=0.2` dipakai untuk reproduksibilitas.
- Model tidak memakai `Formatted Date` agar tidak terjadi kebocoran informasi
  waktu (target suhu berkorelasi dengan musim).
