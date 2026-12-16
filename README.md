# StrokeCare AI — Final Project Data Mining & Visualization

Dashboard interaktif Streamlit bertema klinik merah-putih untuk analisis faktor risiko stroke, evaluasi pemodelan data tidak seimbang (*imbalanced classification*), dan skrining risiko berbasis Explainable AI (SHAP).

## Anggota Kelompok
- Baiq Bening Rahmadiani (5003241094)
- Fitriana Puji Setyowati (5003241072)
- Zahwa Erinda Putri (5003241177)

## Struktur Repositori GitHub
```text
.
├── .streamlit/
│   └── config.toml
├── data/
│   ├── stroke_clean.xlsx              # dari Anggota 1 (wajib salah satu: xlsx atau csv)
│   └── statistika_deskriptif.xlsx     # opsional (dari Anggota 1)
├── artifacts/                         # opsional — ekstrak hasil Anggota 2 ke sini
│   ├── best_model_pipeline.joblib
│   ├── model_metadata.json
│   ├── cv_results.csv
│   ├── filter_selection.csv
│   ├── oof_predictions.csv
│   └── shap_background.csv
├── app.py
└── requirements.txt
```

## Cara Deploy ke Streamlit Community Cloud
1. Buat repositori publik baru di GitHub dan unggah seluruh file di atas.
2. Masukkan file `stroke_clean.xlsx` dari Anggota 1 ke dalam folder `data/`.
3. (Opsional saat final) Ekstrak `artifacts_for_streamlit.zip` dari Anggota 2 ke dalam folder `artifacts/`.
4. Buka [share.streamlit.io](https://share.streamlit.io) → **Create app** → **Deploy a public app from GitHub** → pilih repositori, branch `main`, dan Main file path `app.py` → klik **Deploy**.
