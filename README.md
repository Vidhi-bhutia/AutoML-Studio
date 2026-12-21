# AutoML-Studio
# AutoML Studio

**From raw data to intelligent predictions.**

AutoML Studio is a local automated machine learning platform. It uploads tabular datasets, including text features, profiles data quality and problem types, trains scikit-learn pipelines, compares metrics, and saves reloadable Joblib models.

## Features

- User registration and login with bearer tokens
- Project management and dataset ownership
- CSV and TSV ingestion supports UTF-8, Windows encodings and BOM-marked UTF-16/32; also supports XLSX, JSON, JSON Lines and Parquet
- Dataset preview, profiling and transparent quality scoring
- Numeric, categorical and mixed preprocessing pipelines
- Classification and regression model comparison
- Per-experiment comparison with the best model highlighted and all candidates downloadable
- Logistic, KNN, decision tree, naive Bayes, SVM, random forest, extra-trees and gradient-boosting training
- Holdout test evaluation and reloadable `.joblib` exports
- Responsive light/dark React interface
- K-Means, MiniBatch K-Means, DBSCAN, agglomerative clustering and Gaussian Mixture clustering
- Isolation Forest, Local Outlier Factor and One-Class SVM anomaly scoring
- CSV downloads for flagged anomaly rows and rows annotated with cluster labels
- Lag-feature random forest time-series forecasting
- Optuna hyperparameter trials
- Native tree and linear model feature explanations
- PDF experiment reports

## Supported Data Modes

- AutoML detects the workflow when a dataset is selected. Sample datasets use their catalog metadata; uploaded datasets use column names, date/numeric patterns, and likely low-cardinality labels paired with text features, so review the detected target when one is shown.
- **Labeled classification:** supervised target columns with two or more categories, using numeric, categorical, and automatically vectorized text features.
- **Labeled regression:** supervised numeric target columns, using numeric, categorical, and automatically vectorized text features.
- **Unlabeled clustering:** numeric feature datasets without a target, using K-Means, MiniBatch K-Means, DBSCAN, agglomerative clustering or Gaussian Mixture Models.
- **Anomaly detection:** numeric datasets without verified labels, using Isolation Forest, Local Outlier Factor or One-Class SVM.
- **Time-series:** a numeric value column with sequential observations and internally generated lag features.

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

## Tests

```powershell
cd backend
py -3 -m pytest
```

## Known limitations

- Training runs synchronously in the local FastAPI process.
- MLflow is not yet integrated as a tracking server.
- ONNX export is not yet implemented.
- The Models page groups runs by dataset, compares supervised candidates within each holdout evaluation, and lists completed clustering/anomaly runs with CSV export.
- Supervised preprocessing detects text columns and vectorizes them with TF-IDF; missing text values are treated as empty strings, numeric-looking strings are converted to numeric features, and high-cardinality ID columns are excluded.
- The supervised library includes Logistic Regression, KNN, Decision Tree, Gaussian Naive Bayes, SVM, Random Forest, Extra Trees and Gradient Boosting for classification, plus Ridge, Lasso, Elastic Net, KNN, Decision Tree, SVR, Random Forest, Extra Trees and Gradient Boosting for regression. Dense-only Gaussian Naive Bayes and Gradient Boosting candidates are skipped when the prepared features are sparse.
- The frontend exposes account, project, upload, supervised training and model registry workflows; advanced visual pipeline editing remains a future contribution area.
- SQLite is suitable for laptop self-hosting. Use PostgreSQL and persistent storage for production.

## Author

Vidhi Bhutia

- GitHub: https://github.com/Vidhi-bhutia
- Portfolio: https://www.vidhibhutia.xyz/