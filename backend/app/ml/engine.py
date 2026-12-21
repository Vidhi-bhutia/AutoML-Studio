from __future__ import annotations

import codecs
import json
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans, MiniBatchKMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM


def read_dataset(path: str) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        return _read_delimited_dataset(path, ",")
    if suffix in {".tsv", ".tab"}:
        return _read_delimited_dataset(path, "\t")
    if suffix == ".xlsx":
        return pd.read_excel(path)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported dataset format: {suffix}")


def _read_delimited_dataset(path: str, separator: str) -> pd.DataFrame:
    with open(path, "rb") as source:
        prefix = source.read(4)

    if prefix.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        encodings = ["utf-32"]
    elif prefix.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encodings = ["utf-16"]
    elif prefix.startswith(codecs.BOM_UTF8):
        encodings = ["utf-8-sig"]
    else:
        encodings = ["utf-8", "cp1252", "latin-1"]

    for encoding in encodings:
        try:
            return pd.read_csv(path, sep=separator, encoding=encoding)
        except UnicodeDecodeError:
            if encoding == encodings[-1]:
                raise
    raise ValueError("Unable to decode delimited dataset")


def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    numeric = df.select_dtypes(include=np.number)
    categorical = df.select_dtypes(exclude=np.number)
    columns = {}
    for name in df.columns:
        series = df[name]
        item: dict[str, Any] = {
            "dtype": str(series.dtype),
            "missing": int(series.isna().sum()),
            "missing_percent": round(float(series.isna().mean() * 100), 2),
            "unique": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series):
            clean = series.dropna()
            item.update({
                "mean": float(clean.mean()) if len(clean) else None,
                "median": float(clean.median()) if len(clean) else None,
                "minimum": float(clean.min()) if len(clean) else None,
                "maximum": float(clean.max()) if len(clean) else None,
                "std": float(clean.std()) if len(clean) else None,
                "skewness": float(clean.skew()) if len(clean) else None,
                "kurtosis": float(clean.kurt()) if len(clean) else None,
            })
        else:
            counts = series.value_counts(dropna=True)
            item.update({
                "most_common": str(counts.index[0]) if len(counts) else None,
                "least_common": str(counts.index[-1]) if len(counts) else None,
            })
        columns[str(name)] = item

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
        "numeric_columns": len(numeric.columns),
        "categorical_columns": len(categorical.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_records": int(df.duplicated().sum()),
        "constant_columns": int((df.nunique(dropna=False) <= 1).sum()),
        "column_details": columns,
    }


def quality_score(df: pd.DataFrame) -> dict[str, Any]:
    completeness = 100 * (1 - df.isna().sum().sum() / max(df.size, 1))
    uniqueness = 100 * (1 - df.duplicated().sum() / max(len(df), 1))
    constant_ratio = (df.nunique(dropna=False) <= 1).mean()
    feature_quality = 100 * (1 - constant_ratio)
    validity = 100 * sum(
        1 for col in df if pd.api.types.is_numeric_dtype(df[col])
        or pd.api.types.is_bool_dtype(df[col])
        or pd.api.types.is_categorical_dtype(df[col])
        or pd.api.types.is_datetime64_any_dtype(df[col])
    ) / max(len(df.columns), 1)
    type_integrity = validity
    consistency = min(100, uniqueness)
    overall = 0.25 * completeness + 0.15 * consistency + 0.20 * validity + 0.15 * uniqueness + 0.15 * type_integrity + 0.10 * feature_quality

    issues = []
    for col in df.columns:
        missing = int(df[col].isna().sum())
        if missing:
            issues.append({"severity": "warning", "column": str(col), "message": f"{col} contains {missing} missing values."})
        if df[col].nunique(dropna=True) <= 1:
            issues.append({"severity": "warning", "column": str(col), "message": f"{col} is constant and carries limited information."})
    duplicates = int(df.duplicated().sum())
    if duplicates:
        issues.append({"severity": "warning", "column": "*", "message": f"{duplicates} duplicate records detected."})

    return {
        "overall": round(float(overall), 2),
        "dimensions": {
            "completeness": round(float(completeness), 2),
            "consistency": round(float(consistency), 2),
            "validity": round(float(validity), 2),
            "uniqueness": round(float(uniqueness), 2),
            "type_integrity": round(float(type_integrity), 2),
            "feature_quality": round(float(feature_quality), 2),
        },
        "issues": issues,
    }


def detect_problem_type(df: pd.DataFrame, target: str) -> tuple[str, str]:
    series = df[target].dropna()
    unique = int(series.nunique())
    ratio = unique / max(len(series), 1)
    if pd.api.types.is_numeric_dtype(series):
        if unique <= 2:
            return "binary_classification", f"The target is binary, with exactly {unique} distinct values."
        if unique <= 20 and ratio < 0.05:
            return "classification", f"The target is numeric with {unique} unique values and low cardinality ratio ({ratio:.3f})."
        return "regression", f"The target is continuous or high-cardinality numeric ({unique} unique values)."
    if unique <= 2:
        return "binary_classification", f"The target has 2 categories."
    return "multiclass_classification", f"The target has {unique} categories."


def recommend_workflow(
    df: pd.DataFrame,
    dataset_name: str = "",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if df.empty or df.isna().all(axis=None):
        return {
            "workflow": "unsupported",
            "target": None,
            "value_column": None,
            "time_column": None,
            "confidence": "high",
            "explanation": "The dataset has no usable values.",
            "target_candidates": [],
        }

    metadata = metadata or {}
    workflow = metadata.get("workflow")
    if workflow:
        return {
            "workflow": workflow,
            "target": metadata.get("target"),
            "value_column": metadata.get("value_column"),
            "time_column": metadata.get("time_column"),
            "confidence": "high",
            "explanation": metadata.get("explanation", "Workflow identified from the sample dataset description."),
            "target_candidates": [metadata["target"]] if metadata.get("target") else [],
        }

    lowered_name = dataset_name.lower()
    date_columns = []
    for column in df.columns:
        series = df[column]
        column_name = str(column).lower()
        if pd.api.types.is_datetime64_any_dtype(series):
            date_columns.append(str(column))
        elif any(token in column_name for token in ("date", "time", "timestamp", "week", "month")):
            values = series.dropna().astype(str)
            if len(values):
                parsed = pd.to_datetime(values, errors="coerce", format="mixed")
                if parsed.notna().mean() >= 0.8:
                    date_columns.append(str(column))

    numeric_columns = [
        str(column) for column in df.select_dtypes(include=np.number).columns
        if df[column].notna().any()
    ]
    if date_columns and numeric_columns:
        preferred_series = next(
            (column for column in numeric_columns if any(token in column.lower() for token in ("sales", "revenue", "amount", "value"))),
            numeric_columns[0],
        )
        return {
            "workflow": "time_series",
            "target": None,
            "value_column": preferred_series,
            "time_column": date_columns[0],
            "confidence": "medium",
            "explanation": f"Detected time-like column '{date_columns[0]}' and numeric series '{preferred_series}'.",
            "target_candidates": [],
        }

    priorities = (
        "target", "label", "class", "category", "sentiment", "is_spam",
        "spam", "outcome", "diagnosis", "churn", "sale_price", "price",
        "species", "y",
    )
    normalized = {str(column).strip().lower().replace(" ", "_"): str(column) for column in df.columns}
    candidates = [
        normalized[name]
        for name in priorities
        if name in normalized and df[normalized[name]].notna().any()
    ]
    if candidates:
        target = candidates[0]
        problem_type, explanation = detect_problem_type(df, target)
        workflow = "classification" if "classification" in problem_type else "regression"
        return {
            "workflow": workflow,
            "target": target,
            "value_column": None,
            "time_column": None,
            "confidence": "medium",
            "explanation": f"Detected likely target column '{target}'. {explanation}",
            "target_candidates": candidates,
        }

    usable_df = df.loc[:, df.notna().any()]
    _, numeric_strings, categorical_columns, text_columns = _feature_roles(usable_df)
    if text_columns:
        possible_targets = []
        for column in categorical_columns + numeric_strings:
            values = usable_df[column].dropna()
            unique_count = values.nunique()
            if 2 <= unique_count <= 50 and unique_count / len(values) <= 0.2:
                possible_targets.append(str(column))

        preferred_names = {"v1", "label", "class", "category", "sentiment", "is_spam", "spam", "target"}
        preferred_targets = [
            column for column in possible_targets
            if _column_name_tokens(column).intersection(preferred_names)
        ]
        if len(preferred_targets) == 1 or (not preferred_targets and len(possible_targets) == 1):
            target = (preferred_targets or possible_targets)[0]
            problem_type, explanation = detect_problem_type(usable_df, target)
            return {
                "workflow": "classification",
                "target": target,
                "value_column": None,
                "time_column": None,
                "confidence": "medium",
                "explanation": f"Detected text features and likely label column '{target}'. {explanation}",
                "target_candidates": [target],
            }

    if not numeric_columns:
        return {
            "workflow": "unsupported",
            "target": None,
            "value_column": None,
            "time_column": None,
            "confidence": "medium",
            "explanation": "No likely target or usable numeric feature columns were found.",
            "target_candidates": [],
        }

    if "anomal" in lowered_name or "transaction" in lowered_name or "fraud" in lowered_name:
        return {
            "workflow": "anomaly_detection",
            "target": None,
            "value_column": None,
            "time_column": None,
            "confidence": "low",
            "explanation": "No target column found; the filename suggests an anomaly-detection task.",
            "target_candidates": [],
        }
    return {
        "workflow": "clustering",
        "target": None,
        "value_column": None,
        "time_column": None,
        "confidence": "low",
        "explanation": "No likely target column was found; clustering is the default unsupervised workflow.",
        "target_candidates": [],
    }


_TEXT_COLUMN_HINTS = {
    "abstract", "answer", "article", "body", "comment", "content", "description",
    "feedback", "headline", "message", "news", "note", "prompt", "query",
    "notes", "question", "review", "sentence", "summary", "text", "title",
    "transcript", "tweet",
}


def _column_name_tokens(column: str) -> set[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(column))
    return set(re.findall(r"[a-z0-9]+", spaced.lower()))


def _identifier_columns(df: pd.DataFrame) -> list[str]:
    identifiers = []
    for column in df.columns:
        values = df[column].dropna()
        unique_ratio = values.nunique() / max(len(values), 1)
        if unique_ratio >= 0.5 and _column_name_tokens(str(column)).intersection({"id", "uuid"}):
            identifiers.append(str(column))
    return identifiers


def _feature_roles(X: pd.DataFrame) -> tuple[list[str], list[str], list[str], list[str]]:
    numeric = [str(column) for column in X.select_dtypes(include=[np.number]).columns]
    numeric_strings = []
    for column in X.columns:
        if column in numeric:
            continue
        values = X[column].dropna()
        if not len(values):
            continue
        converted = pd.to_numeric(values, errors="coerce")
        if converted.notna().mean() >= 0.9 and converted.nunique() > 1:
            numeric_strings.append(str(column))

    text = []
    categorical = []
    for column in X.columns:
        if column in numeric or column in numeric_strings:
            continue
        values = X[column].dropna().astype(str)
        if not len(values) or values.nunique() <= 1:
            categorical.append(str(column))
            continue
        unique_ratio = values.nunique() / len(values)
        average_length = values.str.len().mean()
        is_text = bool(_column_name_tokens(str(column)).intersection(_TEXT_COLUMN_HINTS))
        is_text = is_text or (values.nunique() >= 10 and unique_ratio >= 0.05 and average_length >= 30)
        (text if is_text else categorical).append(str(column))
    return numeric, numeric_strings, categorical, text


def _coerce_numeric_strings(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    converted = frame.copy()
    for column in columns:
        converted[column] = pd.to_numeric(converted[column], errors="coerce")
    return converted


def _normalize_text_values(values: Any) -> np.ndarray:
    if isinstance(values, pd.DataFrame):
        series = values.iloc[:, 0]
    elif isinstance(values, pd.Series):
        series = values
    else:
        series = pd.Series(np.asarray(values).reshape(-1))
    return series.fillna("").astype(str).to_numpy()


def build_training_data(df: pd.DataFrame, target: str):
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' was not found")
    usable = df[target].notna()
    df = df.loc[usable].copy()
    if df.empty:
        raise ValueError(f"Target column '{target}' contains no usable values")
    X = df.drop(columns=[target])
    X = X.loc[:, X.notna().sum() > 0]
    identifiers = _identifier_columns(X)
    if identifiers:
        X = X.drop(columns=identifiers)
    y = df[target]
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after removing empty columns")
    numeric, numeric_strings, categorical, text_columns = _feature_roles(X)
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    transformers = []
    numeric_columns = numeric + numeric_strings
    if numeric_columns:
        transformers.append(("numeric", numeric_pipe, numeric_columns))
    if categorical:
        transformers.append(("categorical", categorical_pipe, categorical))
    for index, column in enumerate(text_columns):
        text_pipe = Pipeline([
            ("normalize", FunctionTransformer(_normalize_text_values, validate=False)),
            ("tfidf", TfidfVectorizer(
                max_features=10000,
                ngram_range=(1, 2),
                token_pattern=r"(?u)\b\w+\b",
            )),
        ])
        transformers.append((f"text_{index}", text_pipe, column))
    preprocessing = Pipeline([
        ("coerce_numeric_strings", FunctionTransformer(
            _coerce_numeric_strings,
            kw_args={"columns": numeric_strings},
            validate=False,
        )),
        ("features", ColumnTransformer(transformers, sparse_threshold=1.0)),
    ])
    return X, y, preprocessing


def train_experiment(df: pd.DataFrame, target: str, problem_type: str, max_models: int = 5) -> dict[str, Any]:
    X, y, preprocessing = build_training_data(df, target)
    _, _, categorical_columns, text_columns = _feature_roles(X)
    has_sparse_features = bool(categorical_columns or text_columns)
    if y.isna().any():
        raise ValueError(f"Target column '{target}' contains missing values")
    class_counts = y.value_counts(dropna=False)
    if len(class_counts) < 2:
        raise ValueError(f"Target column '{target}' has fewer than 2 classes")
    if len(X) < 5:
        raise ValueError("At least 5 rows with usable target values are required")
    stratify = y if problem_type in {"binary_classification", "multiclass_classification", "classification"} else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=stratify
    )

    if problem_type in {"binary_classification", "multiclass_classification", "classification"}:
        candidates = [
            ("Logistic Regression", LogisticRegression(max_iter=1000)),
            ("K-Nearest Neighbours", KNeighborsClassifier()),
            ("Decision Tree", DecisionTreeClassifier(random_state=42)),
            ("Gaussian Naive Bayes", GaussianNB()),
            ("Support Vector Machine", SVC(probability=True, random_state=42)),
            ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=42)),
            ("Extra Trees", ExtraTreesClassifier(n_estimators=100, random_state=42)),
            ("Gradient Boosting", GradientBoostingClassifier(random_state=42)),
        ]
    else:
        candidates = [
            ("Ridge Regression", Ridge()),
            ("Lasso Regression", Lasso(random_state=42)),
            ("Elastic Net", ElasticNet(random_state=42)),
            ("K-Nearest Neighbours", KNeighborsRegressor()),
            ("Decision Tree", DecisionTreeRegressor(random_state=42)),
            ("Support Vector Regressor", SVR()),
            ("Random Forest", RandomForestRegressor(n_estimators=100, random_state=42)),
            ("Extra Trees", ExtraTreesRegressor(n_estimators=100, random_state=42)),
            ("Gradient Boosting", GradientBoostingRegressor(random_state=42)),
        ]
    if has_sparse_features:
        candidates = [
            (name, estimator)
            for name, estimator in candidates
            if name not in {"Gaussian Naive Bayes", "Gradient Boosting"}
        ]

    results = []
    artefacts: dict[str, Pipeline] = {}
    for name, estimator in candidates[:max_models]:
        started = time.perf_counter()
        pipe = Pipeline([("preprocessing", preprocessing), ("model", estimator)])
        pipe.fit(X_train, y_train)
        duration = time.perf_counter() - started
        pred = pipe.predict(X_test)
        if problem_type in {"binary_classification", "multiclass_classification", "classification"}:
            metrics = {
                "accuracy": float(accuracy_score(y_test, pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
                "precision": float(precision_score(y_test, pred, average="weighted", zero_division=0)),
                "recall": float(recall_score(y_test, pred, average="weighted", zero_division=0)),
                "f1": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
            }
            primary = "accuracy"
        else:
            metrics = {
                "mae": float(mean_absolute_error(y_test, pred)),
                "mse": float(mean_squared_error(y_test, pred)),
                "rmse": float(mean_squared_error(y_test, pred) ** 0.5),
                "r2": float(r2_score(y_test, pred)),
            }
            primary = "r2"
        results.append({"name": name, "metrics": metrics, "primary_metric": primary,
                        "primary_score": float(metrics[primary]), "duration_seconds": duration})
        artefacts[name] = pipe

    if problem_type in {"binary_classification", "multiclass_classification", "classification"}:
        best = max(results, key=lambda row: row["primary_score"])
    else:
        best = max(results, key=lambda row: row["primary_score"])
    return {
        "leaderboard": results,
        "best_model": best["name"],
        "primary_metric": best["primary_metric"],
        "primary_score": best["primary_score"],
        "test_rows": int(len(X_test)),
        "training_rows": int(len(X_train)),
        "_artefacts": artefacts,
    }


def save_model(pipeline: Pipeline, path: str) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def load_model(path: str) -> Pipeline:
    return joblib.load(path)


def predict(model_path: str, rows: list[dict[str, Any]]) -> list[Any]:
    model = load_model(model_path)
    frame = pd.DataFrame(rows)
    values = model.predict(frame)
    return [None if pd.isna(v) else (bool(v) if isinstance(v, np.bool_) else v.item() if hasattr(v, "item") else v) for v in values]


def train_unsupervised(
    df: pd.DataFrame,
    algorithm: str = "kmeans",
    k: int = 3,
    contamination: float = 0.05,
    include_row_results: bool = False,
) -> dict[str, Any]:
    X = df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    X = X.dropna(axis=1, how="all")
    if X.shape[1] == 0:
        raise ValueError("Unsupervised learning requires at least one numeric column")
    X = SimpleImputer(strategy="median").fit_transform(X)
    X = StandardScaler().fit_transform(X)
    if k < 2:
        k = 2
    k = min(k, max(2, len(X)))

    if algorithm == "minibatch":
        model = MiniBatchKMeans(n_clusters=k, random_state=42, n_init="auto")
    elif algorithm == "dbscan":
        model = DBSCAN(eps=0.5, min_samples=5)
    elif algorithm == "agglomerative":
        model = AgglomerativeClustering(n_clusters=k)
    elif algorithm == "gmm":
        model = GaussianMixture(n_components=k, random_state=42)
    elif algorithm == "isolation_forest":
        model = IsolationForest(contamination=contamination, random_state=42)
    elif algorithm == "local_outlier_factor":
        model = LocalOutlierFactor(n_neighbors=min(20, len(X)), contamination=contamination)
    elif algorithm == "one_class_svm":
        model = OneClassSVM(nu=contamination)
    else:
        model = KMeans(n_clusters=k, random_state=42, n_init="auto")

    if hasattr(model, "fit_predict"):
        labels = np.asarray(model.fit_predict(X))
    else:
        model.fit(X)
        labels = np.asarray(model.predict(X))

    if algorithm in {"isolation_forest", "local_outlier_factor", "one_class_svm"}:
        flagged = int(np.sum(labels == -1))
        scores = model.decision_function(X) if hasattr(model, "decision_function") else model.score_samples(X)
        result = {
            "algorithm": algorithm,
            "problem_type": "anomaly_detection",
            "rows": int(len(X)),
            "flagged_samples": flagged,
            "contamination": float(contamination),
            "score_summary": {
                "minimum": float(np.min(scores)),
                "maximum": float(np.max(scores)),
                "mean": float(np.mean(scores)),
            },
        }
        if include_row_results:
            result["row_assignments"] = labels.astype(int).tolist()
            result["anomaly_scores"] = (-scores).astype(float).tolist()
        return result

    unique_labels = np.unique(labels)
    usable = len(unique_labels) > 1 and len(unique_labels) < len(labels)
    metrics: dict[str, float] = {}
    if usable:
        metrics["silhouette"] = float(silhouette_score(X, labels))
        metrics["davies_bouldin"] = float(davies_bouldin_score(X, labels))
        metrics["calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
    sizes = {str(int(label)): int(np.sum(labels == label)) for label in unique_labels}
    result = {
        "algorithm": algorithm,
        "problem_type": "clustering",
        "rows": int(len(X)),
        "clusters": int(len(unique_labels)),
        "cluster_sizes": sizes,
        "metrics": metrics,
    }
    if include_row_results:
        result["row_assignments"] = labels.astype(int).tolist()
    return result


def train_time_series(
    df: pd.DataFrame,
    value_column: str,
    horizon: int = 1,
    lag_count: int = 3,
    time_column: str | None = None,
) -> dict[str, Any]:
    if value_column not in df.columns:
        raise ValueError("Value column not found")
    if time_column is not None:
        if time_column not in df.columns:
            raise ValueError("Time column not found")
        ordered = pd.DataFrame({
            "time": pd.to_datetime(df[time_column], errors="coerce", format="mixed"),
            "value": pd.to_numeric(df[value_column], errors="coerce"),
        }).dropna().sort_values("time")
        values = ordered["value"]
    else:
        values = pd.to_numeric(df[value_column], errors="coerce").dropna()
    if len(values) < lag_count + 8:
        raise ValueError("At least lag_count plus 8 observations are required")
    lag_count = min(lag_count, max(1, len(values) // 4))
    frames = []
    for lag in range(1, lag_count + 1):
        frames.append(values.shift(lag).rename(f"lag_{lag}"))
    lagged = pd.concat([values.rename("target"), *frames], axis=1).dropna()
    split = int(len(lagged) * 0.8)
    X_train = lagged.drop(columns=["target"]).iloc[:split]
    y_train = lagged["target"].iloc[:split]
    X_test = lagged.drop(columns=["target"]).iloc[split:]
    y_test = lagged["target"].iloc[split:]
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, prediction))
    rmse = float(mean_squared_error(y_test, prediction) ** 0.5)
    residual = y_test.to_numpy() - prediction
    naive = y_test.shift(1).fillna(y_test.iloc[0]).to_numpy()
    naive_mae = float(mean_absolute_error(y_test.to_numpy(), naive))
    mase = mae / naive_mae if naive_mae else None

    last = values.iloc[-lag_count:].to_numpy()[::-1]
    forecast = []
    for _ in range(max(1, horizon)):
        row = pd.DataFrame([[*last[:lag_count]]], columns=[f"lag_{i}" for i in range(1, lag_count + 1)])
        next_value = float(model.predict(row)[0])
        forecast.append(next_value)
        last = np.concatenate([[next_value], last[:-1]])
    return {
        "problem_type": "time_series",
        "value_column": value_column,
        "observations": int(len(values)),
        "horizon": int(horizon),
        "lag_count": lag_count,
        "holdout_rows": int(len(y_test)),
        "metrics": {"mae": mae, "rmse": rmse, "mase": mase},
        "forecast": forecast,
        "forecast_bias": float(np.mean(residual)),
    }


def tune_random_forest(
    df: pd.DataFrame,
    target: str,
    problem_type: str,
    trials: int = 10,
) -> dict[str, Any]:
    try:
        import optuna
    except ImportError:
        return {
            "available": False,
            "reason": "Optuna is not installed.",
            "trials": [],
        }

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X, y, preprocessing = build_training_data(df, target)
    stratify = y if problem_type in {"binary_classification", "multiclass_classification", "classification"} else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=stratify
    )
    history = []

    def objective(trial):
        n_estimators = trial.suggest_int("n_estimators", 50, 200)
        max_depth = trial.suggest_int("max_depth", 2, 12)
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 5)
        if problem_type in {"binary_classification", "multiclass_classification", "classification"}:
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                random_state=42,
                n_jobs=1,
            )
            score_name = "accuracy"
            score_fn = accuracy_score
        else:
            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                random_state=42,
                n_jobs=1,
            )
            score_name = "r2"
            score_fn = r2_score
        pipe = Pipeline([("preprocessing", preprocessing), ("model", model)])
        pipe.fit(X_train, y_train)
        score = float(score_fn(y_test, pipe.predict(X_test)))
        history.append({
            "trial": trial.number,
            "score": score,
            "params": {
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "min_samples_leaf": min_samples_leaf,
            },
        })
        return score

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=max(1, min(trials, 30)), show_progress_bar=False)
    return {
        "available": True,
        "algorithm": "Random Forest",
        "best_params": study.best_params,
        "best_score": float(study.best_value),
        "trials": history,
    }


def drift_report(reference_path: str, current_path: str) -> dict[str, Any]:
    reference = read_dataset(reference_path)
    current = read_dataset(current_path)
    report = {"drifted_features": [], "features": {}, "reference_rows": len(reference), "current_rows": len(current)}
    common = [c for c in reference.columns if c in current.columns]
    for col in common:
        if pd.api.types.is_numeric_dtype(reference[col]) and pd.api.types.is_numeric_dtype(current[col]):
            a = reference[col].dropna().to_numpy()
            b = current[col].dropna().to_numpy()
            if len(a) and len(b):
                statistic, pvalue = stats.ks_2samp(a, b)
                drifted = bool(pvalue < 0.05)
                report["features"][col] = {"method": "kolmogorov_smirnov", "statistic": float(statistic), "p_value": float(pvalue), "drifted": drifted}
                if drifted:
                    report["drifted_features"].append(col)
        else:
            a = reference[col].astype(str).value_counts(normalize=True)
            b = current[col].astype(str).value_counts(normalize=True)
            categories = sorted(set(a.index) | set(b.index))
            observed_a = [a.get(cat, 0) for cat in categories]
            observed_b = [b.get(cat, 0) for cat in categories]
            total = sum(observed_a) + sum(observed_b)
            statistic = float(sum(abs(x-y) for x, y in zip(observed_a, observed_b)))
            drifted = statistic > 0.35
            report["features"][col] = {"method": "absolute_category_distribution_shift", "statistic": statistic, "drifted": drifted}
            if drifted:
                report["drifted_features"].append(col)
    return report
