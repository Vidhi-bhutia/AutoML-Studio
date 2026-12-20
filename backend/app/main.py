import json
import secrets
import numpy as np
from datetime import datetime, timezone
from pathlib import Path
import shutil
from typing import Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from jose import JWTError, jwt
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import Base, engine, get_db
from app.core.security import create_access_token, hash_password, verify_password
from app.ml.engine import (
    detect_problem_type,
    drift_report,
    load_model,
    predict,
    profile_dataset,
    quality_score,
    read_dataset,
    recommend_workflow,
    save_model,
    train_experiment,
    train_unsupervised,
    train_time_series,
    tune_random_forest,
)
from app.models import Dataset, Deployment, Experiment, ModelArtifact, Prediction, Project, User
from app.schemas import ExperimentCreate, LoginRequest, ProjectCreate, ProjectUpdate, RegisterRequest, TokenResponse

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="AutoML Studio",
    description="Local end-to-end automated machine learning platform",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin, "http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SAMPLE_DATASETS = {
    "iris": {
        "filename": "iris.csv",
        "title": "Iris species",
        "category": "Classification",
        "description": "Classify flower species from four measurements.",
        "target": "target",
        "workflow": "classification",
        "source": "Scikit-learn built-in dataset",
        "synthetic": False,
    },
    "wine": {
        "filename": "wine.csv",
        "title": "Wine cultivar",
        "category": "Classification",
        "description": "Identify one of three wine cultivars from chemical measurements.",
        "target": "target",
        "workflow": "classification",
        "source": "Scikit-learn built-in dataset",
        "synthetic": False,
    },
    "breast-cancer": {
        "filename": "breast_cancer.csv",
        "title": "Breast cancer diagnosis",
        "category": "Classification",
        "description": "Educational binary classification dataset; not for clinical use.",
        "target": "target",
        "workflow": "classification",
        "source": "Wisconsin Diagnostic dataset via scikit-learn",
        "synthetic": False,
    },
    "diabetes": {
        "filename": "diabetes.csv",
        "title": "Diabetes progression",
        "category": "Regression",
        "description": "Estimate a numeric disease-progression measure from patient features.",
        "target": "target",
        "workflow": "regression",
        "source": "Scikit-learn built-in dataset",
        "synthetic": False,
    },
    "customer-churn": {
        "filename": "customer_churn_synthetic.csv",
        "title": "Customer churn",
        "category": "Classification",
        "description": "Mixed numeric and categorical customer features with a churn label.",
        "target": "churn",
        "workflow": "classification",
        "source": "Reproducibly generated example data",
        "synthetic": True,
    },
    "house-prices": {
        "filename": "house_prices_synthetic.csv",
        "title": "House prices",
        "category": "Regression",
        "description": "Estimate sale price from property size, age, location and rooms.",
        "target": "sale_price",
        "workflow": "regression",
        "source": "Reproducibly generated example data",
        "synthetic": True,
    },
    "customer-segments": {
        "filename": "customer_segments_unlabeled.csv",
        "title": "Customer segments",
        "category": "Clustering · unlabeled",
        "description": "Discover customer groups without a target column.",
        "target": None,
        "workflow": "clustering",
        "source": "Reproducibly generated example data",
        "synthetic": True,
    },
    "transactions": {
        "filename": "transactions_unlabeled.csv",
        "title": "Transaction anomalies",
        "category": "Anomaly detection · unlabeled",
        "description": "Find unusual transactions; no ground-truth labels are included.",
        "target": None,
        "workflow": "anomaly_detection",
        "source": "Reproducibly generated example data",
        "synthetic": True,
    },
    "retail-sales": {
        "filename": "retail_sales_timeseries_synthetic.csv",
        "title": "Retail sales forecast",
        "category": "Time-series forecasting",
        "description": "Weekly sales with trend, yearly seasonality and promotion effects.",
        "target": "sales",
        "workflow": "time_series",
        "value_column": "sales",
        "time_column": "week_start",
        "source": "Reproducibly generated example data",
        "synthetic": True,
    },
}


def current_user(authorization: str = Header(...), db: Session = Depends(get_db)) -> User:
    if not authorization.startswith("Bearer "):
        raise HTTPException(401, "Invalid authorization header")
    token = authorization[7:]
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=["HS256"])
        user_id = payload.get("sub")
    except JWTError:
        raise HTTPException(401, "Invalid or expired token")
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(401, "User not found")
    return user


def owned_project(db: Session, project_id: str, user: User) -> Project:
    project = db.query(Project).filter(Project.id == project_id, Project.owner_id == user.id).first()
    if not project:
        raise HTTPException(404, "Project not found")
    return project


@app.get("/health")
def health():
    return {"status": "ok", "service": settings.app_name}


@app.post("/auth/register", response_model=TokenResponse)
def register(payload: RegisterRequest, db: Session = Depends(get_db)):
    if db.query(User).filter(User.email == payload.email.lower()).first():
        raise HTTPException(409, "Email already registered")
    user = User(email=payload.email.lower(), name=payload.name, password_hash=hash_password(payload.password))
    db.add(user)
    db.commit()
    db.refresh(user)
    return TokenResponse(access_token=create_access_token(user.id))


@app.post("/auth/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email.lower()).first()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(401, "Invalid email or password")
    return TokenResponse(access_token=create_access_token(user.id))


@app.get("/users/me")
def me(user: User = Depends(current_user)):
    return {"id": user.id, "email": user.email, "name": user.name}


@app.get("/dashboard")
def dashboard(db: Session = Depends(get_db), user: User = Depends(current_user)):
    projects = db.query(Project).filter(Project.owner_id == user.id).all()
    project_ids = [p.id for p in projects]
    datasets = db.query(Dataset).filter(Dataset.project_id.in_(project_ids)).all() if project_ids else []
    experiments = db.query(Experiment).filter(Experiment.project_id.in_(project_ids)).all() if project_ids else []
    models = db.query(ModelArtifact).join(Experiment).filter(Experiment.project_id.in_(project_ids)).all() if project_ids else []
    deployments = db.query(Deployment).join(ModelArtifact, Deployment.model_id == ModelArtifact.id).join(Experiment).filter(Experiment.project_id.in_(project_ids)).all() if project_ids else []
    return {
        "total_projects": len(projects),
        "uploaded_datasets": len(datasets),
        "total_experiments": len(experiments),
        "trained_models": len(models),
        "deployed_models": sum(1 for d in deployments if d.active),
        "active_training_jobs": sum(1 for e in experiments if e.status in {"queued", "running"}),
        "completed_training_jobs": sum(1 for e in experiments if e.status == "completed"),
        "failed_experiments": sum(1 for e in experiments if e.status == "failed"),
        "storage_usage": sum(d.size_bytes for d in datasets),
        "recent_projects": [
            {"id": p.id, "name": p.name, "problem_type": p.problem_type, "updated_at": p.updated_at.isoformat()}
            for p in sorted(projects, key=lambda x: x.updated_at, reverse=True)[:5]
        ],
    }


@app.post("/projects")
def create_project(payload: ProjectCreate, db: Session = Depends(get_db), user: User = Depends(current_user)):
    project = Project(owner_id=user.id, name=payload.name, description=payload.description)
    db.add(project)
    db.commit()
    db.refresh(project)
    return {"id": project.id, "name": project.name, "description": project.description, "problem_type": project.problem_type}


@app.get("/projects")
def list_projects(db: Session = Depends(get_db), user: User = Depends(current_user)):
    projects = db.query(Project).filter(Project.owner_id == user.id).order_by(Project.updated_at.desc()).all()
    return [{"id": p.id, "name": p.name, "description": p.description, "problem_type": p.problem_type,
             "archived": p.archived, "updated_at": p.updated_at.isoformat()} for p in projects]


@app.get("/projects/{project_id}")
def get_project(project_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    p = owned_project(db, project_id, user)
    datasets = db.query(Dataset).filter(Dataset.project_id == p.id).all()
    experiments = db.query(Experiment).filter(Experiment.project_id == p.id).order_by(Experiment.updated_at.desc()).all()
    return {
        "id": p.id, "name": p.name, "description": p.description, "problem_type": p.problem_type,
        "datasets": [{"id": d.id, "name": d.name, "rows": d.rows, "columns": d.columns} for d in datasets],
        "experiments": [{"id": e.id, "status": e.status, "target": e.target, "best_model": e.best_model,
                         "problem_type": e.problem_type, "results": json.loads(e.results_json)} for e in experiments],
    }


@app.patch("/projects/{project_id}")
def update_project(project_id: str, payload: ProjectUpdate, db: Session = Depends(get_db), user: User = Depends(current_user)):
    p = owned_project(db, project_id, user)
    if payload.name is not None:
        p.name = payload.name
    if payload.description is not None:
        p.description = payload.description
    if payload.archived is not None:
        p.archived = payload.archived
    p.updated_at = datetime.now(timezone.utc)
    db.commit()
    return {"id": p.id, "name": p.name, "description": p.description, "archived": p.archived}


@app.delete("/projects/{project_id}")
def delete_project(project_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    p = owned_project(db, project_id, user)
    datasets = db.query(Dataset).filter(Dataset.project_id == p.id).all()
    experiments = db.query(Experiment).filter(Experiment.project_id == p.id).all()
    experiment_ids = [experiment.id for experiment in experiments]
    artifacts = (
        db.query(ModelArtifact)
        .filter(ModelArtifact.experiment_id.in_(experiment_ids))
        .all()
        if experiment_ids else []
    )
    artifact_ids = [artifact.id for artifact in artifacts]
    dataset_paths = [Path(dataset.file_path) for dataset in datasets]
    model_paths = [Path(artifact.file_path) for artifact in artifacts]

    try:
        if artifact_ids:
            db.query(Prediction).filter(Prediction.model_id.in_(artifact_ids)).delete(synchronize_session=False)
            db.query(Deployment).filter(Deployment.model_id.in_(artifact_ids)).delete(synchronize_session=False)
            db.query(ModelArtifact).filter(ModelArtifact.id.in_(artifact_ids)).delete(synchronize_session=False)
        if experiment_ids:
            db.query(Experiment).filter(Experiment.id.in_(experiment_ids)).delete(synchronize_session=False)
        db.query(Dataset).filter(Dataset.project_id == p.id).delete(synchronize_session=False)
        db.delete(p)
        db.commit()
    except Exception:
        db.rollback()
        raise

    storage_root = settings.storage_path.resolve()
    for path in dataset_paths + model_paths:
        resolved = path.resolve()
        if resolved.is_relative_to(storage_root) and resolved.is_file():
            resolved.unlink()
    return {"deleted": True}


def sample_dataset_path(filename: str) -> Path:
    return Path(__file__).resolve().parents[2] / "sample_datasets" / filename


@app.get("/sample-datasets")
def list_sample_datasets(user: User = Depends(current_user)):
    catalog = []
    for slug, details in SAMPLE_DATASETS.items():
        path = sample_dataset_path(details["filename"])
        if not path.is_file():
            continue
        frame = read_dataset(str(path))
        catalog.append({
            "slug": slug,
            **details,
            "rows": int(len(frame)),
            "columns": int(len(frame.columns)),
            "size_bytes": path.stat().st_size,
        })
    return catalog


@app.post("/projects/{project_id}/sample-datasets/{slug}")
def import_sample_dataset(
    project_id: str,
    slug: str,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    owned_project(db, project_id, user)
    sample = SAMPLE_DATASETS.get(slug)
    if not sample:
        raise HTTPException(404, "Sample dataset not found")
    source = sample_dataset_path(sample["filename"])
    if not source.is_file():
        raise HTTPException(404, "Sample dataset file is missing; regenerate sample datasets first")
    frame = read_dataset(str(source))
    path = settings.storage_path / "datasets" / f"{secrets.token_hex(8)}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, path)
    profile = profile_dataset(frame)
    profile["automl"] = {
        key: sample[key]
        for key in ("workflow", "target", "value_column", "time_column", "explanation")
        if key in sample
    }
    quality = quality_score(frame)
    dataset = Dataset(
        project_id=project_id,
        name=sample["filename"],
        file_path=str(path),
        rows=len(frame),
        columns=len(frame.columns),
        size_bytes=path.stat().st_size,
        profile_json=json.dumps(profile),
        quality_json=json.dumps(quality),
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return {
        "id": dataset.id,
        "name": dataset.name,
        "rows": dataset.rows,
        "columns": dataset.columns,
        "category": sample["category"],
        "recommended_target": sample["target"],
        "profile": profile,
        "quality": quality,
    }


@app.post("/datasets")
async def upload_dataset(
    project_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    owned_project(db, project_id, user)
    suffix = Path(file.filename or "dataset").suffix.lower()
    if suffix not in {".csv", ".tsv", ".tab", ".xlsx", ".json", ".jsonl", ".parquet"}:
        raise HTTPException(400, "Unsupported format. Use CSV, TSV, XLSX, JSON, JSON Lines or Parquet.")
    dataset_dir = settings.storage_path / "datasets"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    data = await file.read()
    if not data:
        raise HTTPException(400, "Uploaded file is empty")
    path = dataset_dir / f"{secrets.token_hex(8)}{suffix}"
    path.write_bytes(data)
    try:
        df = read_dataset(str(path))
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(400, f"Unable to parse dataset: {exc}")
    if df.empty:
        path.unlink(missing_ok=True)
        raise HTTPException(400, "The dataset contains no data rows")
    if df.isna().all(axis=None):
        path.unlink(missing_ok=True)
        raise HTTPException(400, "The dataset contains no usable values")
    profile = profile_dataset(df)
    quality = quality_score(df)
    dataset = Dataset(
        project_id=project_id,
        name=file.filename or "dataset",
        file_path=str(path),
        rows=len(df),
        columns=len(df.columns),
        size_bytes=len(data),
        profile_json=json.dumps(profile),
        quality_json=json.dumps(quality),
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return {"id": dataset.id, "name": dataset.name, "rows": dataset.rows, "columns": dataset.columns,
            "profile": profile, "quality": quality}


def get_owned_dataset(db: Session, dataset_id: str, user: User) -> Dataset:
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(404, "Dataset not found")
    owned_project(db, dataset.project_id, user)
    return dataset


@app.get("/datasets/{dataset_id}/preview")
def dataset_preview(dataset_id: str, limit: int = 100, offset: int = 0, db: Session = Depends(get_db), user: User = Depends(current_user)):
    dataset = get_owned_dataset(db, dataset_id, user)
    df = read_dataset(dataset.file_path)
    frame = df.iloc[offset:offset + limit]
    return {"columns": [{"name": str(c), "dtype": str(df[c].dtype)} for c in df.columns],
            "rows": json.loads(frame.to_json(orient="records", date_format="iso")),
            "total": len(df), "offset": offset, "limit": limit}


@app.get("/datasets/{dataset_id}/recommendation")
def dataset_recommendation(dataset_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    dataset = get_owned_dataset(db, dataset_id, user)
    df = read_dataset(dataset.file_path)
    profile = json.loads(dataset.profile_json)
    return recommend_workflow(df, dataset.name, profile.get("automl"))


@app.get("/datasets/{dataset_id}/profile")
def dataset_profile(dataset_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    dataset = get_owned_dataset(db, dataset_id, user)
    return json.loads(dataset.profile_json)


@app.get("/datasets/{dataset_id}/quality")
def dataset_quality(dataset_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    dataset = get_owned_dataset(db, dataset_id, user)
    return json.loads(dataset.quality_json)


@app.post("/recommendations/detect")
def recommend_target(project_id: str, dataset_id: str, target: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    owned_project(db, project_id, user)
    dataset = get_owned_dataset(db, dataset_id, user)
    df = read_dataset(dataset.file_path)
    if target not in df.columns:
        raise HTTPException(400, "Target column not found")
    problem_type, explanation = detect_problem_type(df, target)
    rule_models = ["Logistic Regression", "Random Forest", "Extra Trees", "Gradient Boosting"] if problem_type.endswith("classification") else ["Ridge Regression", "Random Forest", "Extra Trees", "Gradient Boosting"]
    return {"problem_type": problem_type, "explanation": explanation, "recommended_models": rule_models}


@app.post("/experiments")
def start_experiment(payload: ExperimentCreate, db: Session = Depends(get_db), user: User = Depends(current_user)):
    owned_project(db, payload.project_id, user)
    dataset = get_owned_dataset(db, payload.dataset_id, user)
    df = read_dataset(dataset.file_path)
    if payload.target not in df.columns:
        raise HTTPException(400, "Target column not found")
    problem_type, explanation = detect_problem_type(df, payload.target)
    experiment = Experiment(
        project_id=payload.project_id,
        dataset_id=payload.dataset_id,
        target=payload.target,
        problem_type=problem_type,
        status="running",
        config_json=json.dumps({"mode": payload.mode, "target": payload.target, "explanation": explanation}),
    )
    db.add(experiment)
    db.commit()
    db.refresh(experiment)
    try:
        result = train_experiment(df, payload.target, problem_type, payload.max_models)
        artefacts = result.pop("_artefacts")
        artefact_dir = settings.storage_path / "models"
        for name, pipeline in artefacts.items():
            safe_name = name.lower().replace(" ", "-")
            path = artefact_dir / f"{experiment.id}-{safe_name}.joblib"
            save_model(pipeline, str(path))
            item = next(row for row in result["leaderboard"] if row["name"] == name)
            artifact = ModelArtifact(
                experiment_id=experiment.id,
                name=name,
                algorithm=name,
                file_path=str(path),
                primary_metric=item["primary_metric"],
                primary_score=item["primary_score"],
                metrics_json=json.dumps(item["metrics"]),
            )
            db.add(artifact)
        experiment.status = "completed"
        experiment.results_json = json.dumps(result)
        experiment.best_model = result["best_model"]
        project = db.query(Project).filter(Project.id == payload.project_id).first()
        project.problem_type = problem_type
        db.commit()
    except Exception as exc:
        experiment.status = "failed"
        experiment.results_json = json.dumps({"error": str(exc)})
        db.commit()
        raise HTTPException(500, f"Training failed: {exc}")
    return {"id": experiment.id, "status": experiment.status, "problem_type": problem_type,
            "explanation": explanation, **result}


@app.get("/experiments/{experiment_id}")
def experiment_detail(experiment_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not experiment:
        raise HTTPException(404, "Experiment not found")
    owned_project(db, experiment.project_id, user)
    return {"id": experiment.id, "status": experiment.status, "target": experiment.target,
            "problem_type": experiment.problem_type, "best_model": experiment.best_model,
            "results": json.loads(experiment.results_json)}


@app.post("/training/unsupervised")
def start_unsupervised(
    project_id: str,
    dataset_id: str,
    algorithm: str = "kmeans",
    k: int = 3,
    contamination: float = 0.05,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    owned_project(db, project_id, user)
    dataset = get_owned_dataset(db, dataset_id, user)
    result = train_unsupervised(read_dataset(dataset.file_path), algorithm, k, contamination)
    experiment = Experiment(
        project_id=project_id,
        dataset_id=dataset_id,
        target="",
        problem_type=result["problem_type"],
        status="completed",
        config_json=json.dumps({
            "algorithm": algorithm,
            "k": k,
            "contamination": contamination,
        }),
        results_json=json.dumps(result),
        best_model=algorithm,
    )
    db.add(experiment)
    db.commit()
    db.refresh(experiment)
    return {"id": experiment.id, **result}


@app.get("/training/unsupervised/export")
def export_unsupervised_rows(
    project_id: str,
    dataset_id: str,
    algorithm: str = "kmeans",
    k: int = 3,
    contamination: float = 0.05,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    owned_project(db, project_id, user)
    dataset = get_owned_dataset(db, dataset_id, user)
    frame = read_dataset(dataset.file_path)
    result = train_unsupervised(
        frame,
        algorithm,
        k,
        contamination,
        include_row_results=True,
    )
    assignments = np.asarray(result["row_assignments"])
    exported = frame.copy().reset_index(drop=True)
    source_column = "automl_source_row"
    suffix = 2
    while source_column in exported.columns:
        source_column = f"automl_source_row_{suffix}"
        suffix += 1
    exported.insert(0, source_column, np.arange(1, len(exported) + 1))

    if result["problem_type"] == "anomaly_detection":
        flagged = assignments == -1
        exported = exported.iloc[np.flatnonzero(flagged)].copy()
        score_column = "automl_anomaly_score"
        suffix = 2
        while score_column in exported.columns:
            score_column = f"automl_anomaly_score_{suffix}"
            suffix += 1
        exported[score_column] = np.asarray(result["anomaly_scores"])[flagged]
        filename = "flagged-anomalies.csv"
    else:
        cluster_column = "automl_cluster"
        suffix = 2
        while cluster_column in exported.columns:
            cluster_column = f"automl_cluster_{suffix}"
            suffix += 1
        exported[cluster_column] = assignments
        filename = "clustered-rows.csv"

    def csv_chunks():
        yield exported.iloc[:0].to_csv(index=False)
        for start in range(0, len(exported), 1000):
            yield exported.iloc[start:start + 1000].to_csv(index=False, header=False)

    return StreamingResponse(
        csv_chunks(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/training/time-series")
def start_time_series(
    project_id: str,
    dataset_id: str,
    value_column: str,
    horizon: int = 1,
    lag_count: int = 3,
    time_column: Optional[str] = None,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    owned_project(db, project_id, user)
    dataset = get_owned_dataset(db, dataset_id, user)
    return train_time_series(read_dataset(dataset.file_path), value_column, horizon, lag_count, time_column)


@app.post("/training/optimise")
def optimise_experiment(
    experiment_id: str,
    trials: int = 10,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not experiment:
        raise HTTPException(404, "Experiment not found")
    owned_project(db, experiment.project_id, user)
    dataset = get_owned_dataset(db, experiment.dataset_id, user)
    df = read_dataset(dataset.file_path)
    return tune_random_forest(df, experiment.target, experiment.problem_type, trials)


@app.get("/models")
def list_models(
    project_id: Optional[str] = None,
    dataset_id: Optional[str] = None,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    projects = db.query(Project).filter(Project.owner_id == user.id).all()
    ids = [p.id for p in projects]
    if project_id:
        project = owned_project(db, project_id, user)
        ids = [project.id]
    if dataset_id:
        dataset = get_owned_dataset(db, dataset_id, user)
        if dataset.project_id not in ids:
            raise HTTPException(404, "Dataset not found")
        ids = [dataset.project_id]
    if not ids:
        return []
    artifacts = (
        db.query(ModelArtifact)
        .join(Experiment)
        .filter(Experiment.project_id.in_(ids))
        .order_by(ModelArtifact.created_at.desc())
        .all()
    )
    if dataset_id:
        artifacts = [
            artifact for artifact in artifacts
            if db.query(Experiment).filter(Experiment.id == artifact.experiment_id).first().dataset_id == dataset_id
        ]
    response = []
    for artifact in artifacts:
        experiment = db.query(Experiment).filter(Experiment.id == artifact.experiment_id).first()
        project = db.query(Project).filter(Project.id == experiment.project_id).first()
        dataset = db.query(Dataset).filter(Dataset.id == experiment.dataset_id).first()
        experiment_results = json.loads(experiment.results_json or "{}")
        trained_result = next(
            (row for row in experiment_results.get("leaderboard", []) if row.get("name") == artifact.name),
            {},
        )
        response.append({
            "id": artifact.id,
            "name": artifact.name,
            "algorithm": artifact.algorithm,
            "primary_metric": artifact.primary_metric,
            "primary_score": artifact.primary_score,
            "metrics": json.loads(artifact.metrics_json),
            "stage": artifact.stage,
            "created_at": artifact.created_at.isoformat(),
            "experiment_id": artifact.experiment_id,
            "is_best": artifact.name == experiment.best_model,
            "duration_seconds": trained_result.get("duration_seconds"),
            "project": {"id": project.id, "name": project.name} if project else None,
            "experiment": {"id": experiment.id, "target": experiment.target, "problem_type": experiment.problem_type},
            "dataset": {"id": dataset.id, "name": dataset.name} if dataset else None,
        })
    return response


@app.get("/analysis-runs")
def list_analysis_runs(
    project_id: Optional[str] = None,
    dataset_id: Optional[str] = None,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    projects = db.query(Project).filter(Project.owner_id == user.id).all()
    project_ids = [project.id for project in projects]
    if project_id:
        project = owned_project(db, project_id, user)
        project_ids = [project.id]
    if dataset_id:
        dataset = get_owned_dataset(db, dataset_id, user)
        if dataset.project_id not in project_ids:
            raise HTTPException(404, "Dataset not found")
        project_ids = [dataset.project_id]
    if not project_ids:
        return []

    query = db.query(Experiment).filter(
        Experiment.project_id.in_(project_ids),
        Experiment.problem_type.in_(("clustering", "anomaly_detection")),
        Experiment.status == "completed",
    )
    if dataset_id:
        query = query.filter(Experiment.dataset_id == dataset_id)
    experiments = query.order_by(Experiment.created_at.desc()).all()
    response = []
    for experiment in experiments:
        project = db.query(Project).filter(Project.id == experiment.project_id).first()
        dataset = db.query(Dataset).filter(Dataset.id == experiment.dataset_id).first()
        result = json.loads(experiment.results_json or "{}")
        config = json.loads(experiment.config_json or "{}")
        response.append({
            "id": experiment.id,
            "created_at": experiment.created_at.isoformat(),
            "problem_type": experiment.problem_type,
            "algorithm": config.get("algorithm", experiment.best_model),
            "k": config.get("k", 3),
            "contamination": config.get("contamination", 0.05),
            "rows": result.get("rows", 0),
            "clusters": result.get("clusters"),
            "cluster_sizes": result.get("cluster_sizes", {}),
            "flagged_samples": result.get("flagged_samples"),
            "score_summary": result.get("score_summary", {}),
            "metrics": result.get("metrics", {}),
            "project": {"id": project.id, "name": project.name} if project else None,
            "dataset": {"id": dataset.id, "name": dataset.name} if dataset else None,
        })
    return response


@app.get("/deployments")
def list_deployments(db: Session = Depends(get_db), user: User = Depends(current_user)):
    projects = db.query(Project).filter(Project.owner_id == user.id).all()
    ids = [p.id for p in projects]
    if not ids:
        return []
    deployments = (
        db.query(Deployment)
        .join(ModelArtifact, Deployment.model_id == ModelArtifact.id)
        .join(Experiment)
        .filter(Experiment.project_id.in_(ids))
        .all()
    )
    return [{"id": d.id, "name": d.name, "active": d.active, "model_id": d.model_id,
             "created_at": d.created_at.isoformat()} for d in deployments]


@app.post("/predictions")
def make_prediction(model_id: str, rows: list[dict], db: Session = Depends(get_db), user: User = Depends(current_user)):
    artifact = db.query(ModelArtifact).filter(ModelArtifact.id == model_id).first()
    if not artifact:
        raise HTTPException(404, "Model not found")
    experiment = db.query(Experiment).filter(Experiment.id == artifact.experiment_id).first()
    owned_project(db, experiment.project_id, user)
    started = datetime.now(timezone.utc)
    values = predict(artifact.file_path, rows)
    latency = (datetime.now(timezone.utc) - started).total_seconds() * 1000
    for row, value in zip(rows, values):
        db.add(Prediction(model_id=model_id, input_json=json.dumps(row), output_json=json.dumps(value), latency_ms=latency))
    db.commit()
    return {"predictions": values, "latency_ms": round(latency, 3)}


@app.post("/deployments")
def create_deployment(model_id: str, name: str = "Local deployment", db: Session = Depends(get_db), user: User = Depends(current_user)):
    artifact = db.query(ModelArtifact).filter(ModelArtifact.id == model_id).first()
    if not artifact:
        raise HTTPException(404, "Model not found")
    experiment = db.query(Experiment).filter(Experiment.id == artifact.experiment_id).first()
    owned_project(db, experiment.project_id, user)
    deployment = Deployment(model_id=model_id, name=name, api_key=secrets.token_urlsafe(32), active=True)
    db.add(deployment)
    db.commit()
    db.refresh(deployment)
    return {"id": deployment.id, "name": deployment.name, "api_key": deployment.api_key, "active": deployment.active}


@app.post("/api/v1/deployments/{deployment_id}/predict")
def deployed_predict(deployment_id: str, rows: list[dict], x_api_key: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    deployment = db.query(Deployment).filter(Deployment.id == deployment_id).first()
    if not deployment or not deployment.active:
        raise HTTPException(404, "Deployment not available")
    if secrets.compare_digest(deployment.api_key, x_api_key or "") is False:
        raise HTTPException(401, "Invalid API key")
    artifact = db.query(ModelArtifact).filter(ModelArtifact.id == deployment.model_id).first()
    started = datetime.now(timezone.utc)
    values = predict(artifact.file_path, rows)
    latency = (datetime.now(timezone.utc) - started).total_seconds() * 1000
    for row, value in zip(rows, values):
        db.add(Prediction(model_id=artifact.id, input_json=json.dumps(row), output_json=json.dumps(value), latency_ms=latency))
    db.commit()
    return {"predictions": values, "latency_ms": round(latency, 3)}


@app.get("/api/v1/deployments/{deployment_id}/health")
def deployment_health(deployment_id: str, db: Session = Depends(get_db)):
    deployment = db.query(Deployment).filter(Deployment.id == deployment_id).first()
    if not deployment:
        raise HTTPException(404, "Deployment not found")
    return {"status": "active" if deployment.active else "inactive", "deployment_id": deployment.id}


@app.get("/api/v1/deployments/{deployment_id}/schema")
def deployment_schema(deployment_id: str, db: Session = Depends(get_db)):
    deployment = db.query(Deployment).filter(Deployment.id == deployment_id).first()
    if not deployment:
        raise HTTPException(404, "Deployment not found")
    artifact = db.query(ModelArtifact).filter(ModelArtifact.id == deployment.model_id).first()
    experiment = db.query(Experiment).filter(Experiment.id == artifact.experiment_id).first()
    dataset = db.query(Dataset).filter(Dataset.id == experiment.dataset_id).first()
    df = read_dataset(dataset.file_path)
    return {
        "target": experiment.target,
        "problem_type": experiment.problem_type,
        "features": [
            {"name": str(column), "type": str(df[column].dtype)}
            for column in df.columns if column != experiment.target
        ],
    }


@app.get("/api/v1/deployments/{deployment_id}/metrics")
def deployment_metrics(deployment_id: str, db: Session = Depends(get_db)):
    deployment = db.query(Deployment).filter(Deployment.id == deployment_id).first()
    if not deployment:
        raise HTTPException(404, "Deployment not found")
    predictions = db.query(Prediction).filter(Prediction.model_id == deployment.model_id).all()
    latencies = [p.latency_ms for p in predictions]
    latencies.sort()
    if latencies:
        p50 = latencies[len(latencies) // 2]
        p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))]
        p99 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.99))]
    else:
        p50 = p95 = p99 = 0.0
    return {
        "total_predictions": len(predictions),
        "average_latency_ms": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "p50_latency_ms": round(p50, 3),
        "p95_latency_ms": round(p95, 3),
        "p99_latency_ms": round(p99, 3),
    }


@app.post("/drift")
def data_drift(reference_dataset_id: str, current_dataset_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    reference = get_owned_dataset(db, reference_dataset_id, user)
    current = get_owned_dataset(db, current_dataset_id, user)
    return drift_report(reference.file_path, current.file_path)


@app.get("/models/{model_id}/explain")
def explain_model(model_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    artifact = db.query(ModelArtifact).filter(ModelArtifact.id == model_id).first()
    if not artifact:
        raise HTTPException(404, "Model not found")
    experiment = db.query(Experiment).filter(Experiment.id == artifact.experiment_id).first()
    owned_project(db, experiment.project_id, user)
    model = load_model(artifact.file_path)
    estimator = model.named_steps["model"]
    preprocessing = model.named_steps["preprocessing"]
    feature_names = list(preprocessing.get_feature_names_out())
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
        method = "native_tree_feature_importance"
    elif hasattr(estimator, "coef_"):
        coef = estimator.coef_
        values = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        method = "mean_absolute_linear_coefficient"
    else:
        values = np.zeros(len(feature_names))
        method = "unavailable_for_this_estimator"
    ranked = sorted(
        [{"feature": str(name), "importance": float(value)} for name, value in zip(feature_names, values)],
        key=lambda item: item["importance"],
        reverse=True,
    )
    return {"method": method, "features": ranked[:25]}


@app.get("/predictions")
def list_predictions(model_id: Optional[str] = None, db: Session = Depends(get_db), user: User = Depends(current_user)):
    projects = db.query(Project).filter(Project.owner_id == user.id).all()
    ids = [p.id for p in projects]
    if not ids:
        return []
    query = db.query(Prediction).join(ModelArtifact).join(Experiment).filter(Experiment.project_id.in_(ids))
    if model_id:
        query = query.filter(Prediction.model_id == model_id)
    records = query.order_by(Prediction.created_at.desc()).limit(100).all()
    return [
        {
            "id": record.id,
            "model_id": record.model_id,
            "input": json.loads(record.input_json),
            "output": json.loads(record.output_json),
            "latency_ms": record.latency_ms,
            "created_at": record.created_at.isoformat(),
        }
        for record in records
    ]


@app.get("/reports/experiment/{experiment_id}")
def experiment_report(experiment_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    from io import BytesIO
    from fastapi.responses import StreamingResponse
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not experiment:
        raise HTTPException(404, "Experiment not found")
    owned_project(db, experiment.project_id, user)
    result = json.loads(experiment.results_json)
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    pdf.setTitle("AutoML Studio Experiment Report")
    pdf.drawString(72, 750, "AutoML Studio - Experiment Report")
    pdf.drawString(72, 730, f"Experiment: {experiment.id}")
    pdf.drawString(72, 710, f"Target: {experiment.target}")
    pdf.drawString(72, 690, f"Problem type: {experiment.problem_type}")
    pdf.drawString(72, 670, f"Status: {experiment.status}")
    pdf.drawString(72, 650, f"Best model: {experiment.best_model}")
    y = 620
    leaderboard = result.get("leaderboard", [])
    for row in leaderboard:
        text = f"{row['name']} - {row['primary_metric']}: {row['primary_score']:.4f}"
        pdf.drawString(72, y, text)
        y -= 22
    pdf.drawString(72, 80, "Generated locally with real model evaluation metrics.")
    pdf.save()
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="application/pdf", headers={
        "Content-Disposition": f"attachment; filename=experiment-{experiment_id}.pdf"
    })


@app.get("/models/{model_id}/export")
def export_model(model_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    artifact = db.query(ModelArtifact).filter(ModelArtifact.id == model_id).first()
    if not artifact:
        raise HTTPException(404, "Model not found")
    experiment = db.query(Experiment).filter(Experiment.id == artifact.experiment_id).first()
    owned_project(db, experiment.project_id, user)
    if not Path(artifact.file_path).exists():
        raise HTTPException(404, "Model artefact missing")
    return FileResponse(artifact.file_path, filename=f"{artifact.name}.joblib", media_type="application/octet-stream")
