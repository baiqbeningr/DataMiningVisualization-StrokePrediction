# StrokeScope — Stroke Risk Analysis & Prediction

Interactive Streamlit dashboard for Exploratory Data Analysis, Imbalanced Machine Learning Prediction, and SHAP-Based Explainability.

## Repository Structure
```text
.
├── .streamlit/
│   └── config.toml
├── assets/
│   ├── logo_its.png                 # Official ITS logo (add authentic asset)
│   └── logo_statistika_its.png      # Official Department of Statistics ITS logo (add authentic asset)
├── data/
│   ├── stroke_clean.xlsx            # Sheet: clean_data (5,109 observations)
│   └── statistika_deskriptif.xlsx   # Optional: BMI imputation RMSE table
├── artifacts/
│   ├── best_model_pipeline.joblib
│   ├── model_metadata.json
│   ├── cv_results.csv
│   ├── filter_selection.csv
│   ├── oof_predictions.csv
│   ├── test_predictions.csv
│   ├── thr_all_models.csv
│   └── shap_background.csv          # Optional (recommended for exact training background)
├── app.py
└── requirements.txt
```
