# AutoML-Studio
# AutoML Studio

**From raw data to intelligent predictions.**

AutoML Studio is a self-hostable, end-to-end automated machine learning platform. It uploads real structured datasets, profiles them, detects data quality issues and problem types, trains scikit-learn pipelines, compares validation metrics, saves reloadable Joblib artefacts, predicts in real data, and exposes local authenticated deployments.

## Features

- User registration and login with bearer tokens
- Project management and dataset ownership
- CSV, TSV, XLSX, JSON, JSON Lines and Parquet ingestion
- Dataset preview, profiling and transparent quality scoring
- Numeric, categorical and mixed preprocessing pipelines
- Classification and regression model comparison
- Holdout test evaluation and reloadable `.joblib` exports
- Individual and batch predictions
- API-key secured local deployments
- Kolmogorov-Smirnov and category-distribution drift reports
- Responsive light/dark React interface
- K-Means, MiniBatch K-Means, DBSCAN, agglomerative clustering and Gaussian Mixture clustering
- Isolation Forest, Local Outlier Factor and One-Class SVM anomaly scoring
- Lag-feature random forest time-series forecasting
- Optuna hyperparameter trials
- Native tree and linear model feature explanations
- PDF experiment reports
- Local deployment health, schema and latency metrics
- Celery/Redis worker scaffold

## Architecture

```text
React/Vite frontend -> FastAPI REST API -> ML engine
                                      -> SQLite/PostgreSQL via SQLAlchemy
                                      -> Filesystem model/dataset storage
```

The machine learning engine is independent of the API and can be used directly from `app.ml.engine`.

## Quick start

### Backend

```powershell
cd backend
py -3 -m pip install -r requirements.txt
py -3 -m alembic upgrade head
py -3 -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs`.

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

Create an account in the UI, create a project, then upload a dataset.

## Docker

```powershell
docker compose up --build
```

Frontend: `http://localhost:5173`

API: `http://localhost:8000`

## Database

The default is a local SQLite database at `backend/automl.db`. Set `DATABASE_URL` for PostgreSQL:

```text
DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/automl
```

SQLAlchemy creates the tables at startup. Production deployments should use Alembic migrations and a persistent PostgreSQL service.

Run migrations from the repository `backend` directory:

```powershell
cd backend
py -3 -m alembic upgrade head
py -3 -m alembic current
```

For a database that already contains tables created before migrations were enabled, mark the existing schema once:

```powershell
py -3 -m alembic stamp head
```

## Sample datasets

```powershell
cd sample_datasets
py -3 generate_samples.py
```

Generated Iris, Breast Cancer and Diabetes datasets come from scikit-learn. These are educational datasets, not clinical or financial advice.

## Tests

```powershell
cd backend
py -3 -m pytest
```

## Deployment API

Create a deployment from a completed model, then call:

```text
POST /api/v1/deployments/{deployment_id}/predict
x-api-key: <deployment-api-key>
Content-Type: application/json

[{"feature_name": "value"}]
```

In the current Docker/setup, the frontend proxies `/api` to FastAPI.

## Known limitations

- Supervised training currently runs synchronously in FastAPI; the Celery/Redis worker scaffold is available for Docker workers.
- MLflow is not yet integrated as a tracking server.
- ONNX export is not yet implemented.
- The implemented supervised library includes Logistic Regression, Random Forest, Extra Trees and Gradient Boosting for classification, plus Ridge, Random Forest, Extra Trees and Gradient Boosting for regression.
- The frontend exposes core account, project, upload, supervised, registry and monitoring workflows; advanced visual pipeline editing remains a future contribution area.
- SQLite is suitable for laptop self-hosting. Use PostgreSQL and persistent storage for production.

## Author

Vidhi Bhutia

- GitHub: https://github.com/Vidhi-bhutia
- Portfolio: https://www.vidhibhutia.xyz/