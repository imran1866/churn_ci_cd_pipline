# Predict Customer Churn with CI/CD Pipeline

Repository scaffold for a complete ML project that:
- trains a churn prediction model (scikit-learn)
- exposes an inference API (Flask)
- contains unit tests (pytest)
- includes GitHub Actions workflows for CI and CD (build & push Docker image)
- uses a synthetic data generator so you can run end-to-end immediately

## Quick start (local)
1. Create and activate Python venv:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # or .venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```
2. Generate synthetic data:
   ```bash
   python tools/generate_synthetic_data.py --rows 1000 --out data/churn_data.csv
   ```
3. Train model:
   ```bash
   python src/train.py --data-path data/churn_data.csv --output models/model.joblib
   ```
4. Run API:
   ```bash
   python src/app.py
   ```
   POST JSON `{"features": [[...]]}` to `/predict`

## CI/CD
- `.github/workflows/ci.yml` runs tests and lint (pytest, flake8).
- `.github/workflows/cd.yml` builds Docker image and pushes to Docker Hub — set `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` secrets in your GitHub repo.

## What to edit
- `src/features.py`: feature engineering pipeline (simple example).
- `src/model.py`: model creation & serialization.
- `src/app.py`: inference API — adapt input validation for your real data.

