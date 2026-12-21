import pandas as pd

from app.ml.engine import (
    detect_problem_type,
    profile_dataset,
    quality_score,
    recommend_workflow,
    read_dataset,
    save_model,
    predict,
    train_experiment,
    train_unsupervised,
    train_time_series,
    tune_random_forest,
)


def test_profile_and_quality_are_real():
    df = pd.DataFrame({"age": [20, 30, None, 40], "group": ["a", "a", "b", None]})
    profile = profile_dataset(df)
    quality = quality_score(df)
    assert profile["rows"] == 4
    assert profile["missing_values"] == 2
    assert 0 <= quality["overall"] <= 100


def test_read_dataset_supports_legacy_encoded_text_csv(tmp_path):
    dataset = tmp_path / "messages.csv"
    dataset.write_bytes("message,label\nCafé receipt,ham\nOffer ends today,spam\n".encode("cp1252"))

    frame = read_dataset(str(dataset))

    assert frame["message"].tolist() == ["Café receipt", "Offer ends today"]
    assert frame["label"].tolist() == ["ham", "spam"]


def test_problem_detection_requires_target_continuity():
    numeric = pd.DataFrame({"target": [0, 1, 0, 1, 0, 1]})
    categorical = pd.DataFrame({"target": ["red", "blue", "red", "green"]})
    problem, _ = detect_problem_type(numeric, "target")
    assert problem == "binary_classification"
    problem, _ = detect_problem_type(categorical, "target")
    assert problem == "multiclass_classification"


def test_workflow_detection_covers_labeled_unlabeled_and_time_series_data():
    labeled = pd.DataFrame({"feature": [1, 2, 3, 4], "target": [0, 1, 0, 1]})
    detected = recommend_workflow(labeled, "labeled.csv")
    assert detected["workflow"] == "classification"
    assert detected["target"] == "target"

    unlabeled = pd.DataFrame({"visits": [2, 4, 8], "spend": [10.0, 25.0, 70.0]})
    detected = recommend_workflow(unlabeled, "customers.csv")
    assert detected["workflow"] == "clustering"
    assert detected["target"] is None

    unsupported = recommend_workflow(pd.DataFrame({"name": ["a", "b"]}), "names.csv")
    assert unsupported["workflow"] == "unsupported"

    series = pd.DataFrame({
        "week_start": pd.date_range("2025-01-01", periods=12, freq="W"),
        "sales": [float(value) for value in range(12)],
    })
    detected = recommend_workflow(series, "retail.csv")
    assert detected["workflow"] == "time_series"
    assert detected["value_column"] == "sales"
    assert detected["time_column"] == "week_start"

    spam = pd.DataFrame({
        "v1": ["spam" if index % 2 else "ham" for index in range(60)],
        "v2": [
            f"{'Claim your special offer' if index % 2 else 'Hi, are we still meeting'} message number {index} today"
            for index in range(60)
        ],
        "Unnamed: 2": [None] * 60,
    })
    detected = recommend_workflow(spam, "spam.csv")
    assert detected["workflow"] == "classification"
    assert detected["target"] == "v1"

    text_without_labels = pd.DataFrame({
        "document": [f"An unlabeled document with enough unique text content number {index}" for index in range(20)]
    })
    assert recommend_workflow(text_without_labels, "documents.csv")["workflow"] == "unsupported"


def test_training_rejects_an_all_missing_target():
    df = pd.DataFrame({
        "feature": [1.0, 2.0, 3.0, 4.0],
        "diagnosis": [None, None, None, None],
    })
    try:
        train_experiment(df, "diagnosis", "classification", max_models=2)
    except ValueError as exc:
        assert "contains no usable values" in str(exc)
    else:
        raise AssertionError("All-missing target was accepted")


def test_classification_training_and_reload(tmp_path):
    from sklearn.datasets import load_iris
    iris = load_iris(as_frame=True)
    df = iris.frame
    result = train_experiment(df, "target", "classification", max_models=3)
    assert result["leaderboard"]
    assert result["best_model"]
    artifact = tmp_path / "iris.joblib"
    save_model(next(iter(result["_artefacts"].values())), str(artifact))
    row = df.drop(columns=["target"]).iloc[[0]].to_dict(orient="records")
    values = predict(str(artifact), row)
    assert len(values) == 1


def test_text_and_sparse_categorical_classification_training(tmp_path):
    rows = 64
    df = pd.DataFrame({
        "review_text": [
            None if index % 11 == 0 else
            ("helpful and friendly service" if index % 2 else "slow and disappointing service")
            for index in range(rows)
        ],
        "contract": ["annual" if index % 2 else "monthly" for index in range(rows)],
        "monthly_charges": [25.0 + index % 17 for index in range(rows)],
        "TotalCharges": ["" if index % 13 == 0 else str(100.0 + index * 12.5) for index in range(rows)],
        "customerID": [f"C{index:04d}" for index in range(rows)],
        "Churn": ["yes" if index % 2 else "no" for index in range(rows)],
    })

    result = train_experiment(df, "Churn", "binary_classification", max_models=8)

    model_names = {model["name"] for model in result["leaderboard"]}
    assert "Gaussian Naive Bayes" not in model_names
    assert "Gradient Boosting" not in model_names
    model = result["_artefacts"][result["best_model"]]
    feature_transformers = model.named_steps["preprocessing"].named_steps["features"].transformers
    assert any(name == "text_0" for name, _, _ in feature_transformers)

    artifact = tmp_path / "text-classifier.joblib"
    save_model(model, str(artifact))
    values = predict(str(artifact), [{
        "review_text": None,
        "contract": "annual",
        "monthly_charges": 40.0,
        "TotalCharges": "250.0",
        "customerID": "C9999",
    }])
    assert len(values) == 1


def test_unsupervised_and_anomaly_training():
    df = pd.DataFrame({
        "x": [0.0, 0.2, 0.1, 10.0, 9.8, 10.2],
        "y": [0.0, 0.1, 0.2, 9.8, 10.0, 10.2],
    })
    clustering = train_unsupervised(df, algorithm="kmeans", k=2)
    anomaly = train_unsupervised(df, algorithm="isolation_forest", contamination=0.2)
    assert clustering["problem_type"] == "clustering"
    assert clustering["clusters"] == 2
    assert anomaly["problem_type"] == "anomaly_detection"
    assert 0 <= anomaly["flagged_samples"] <= len(df)


def test_time_series_lag_forecast_and_optuna():
    df = pd.DataFrame({"sales": [float(i) + (i % 3) for i in range(40)]})
    forecast = train_time_series(df, "sales", horizon=3, lag_count=3)
    assert len(forecast["forecast"]) == 3
    assert forecast["problem_type"] == "time_series"
    assert "mae" in forecast["metrics"]

    dated = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=40, freq="D"),
        "sales": [float(i) + (i % 3) for i in range(40)],
    })
    shuffled = dated.sample(frac=1, random_state=7)
    ordered_result = train_time_series(dated, "sales", horizon=3, lag_count=3, time_column="date")
    shuffled_result = train_time_series(shuffled, "sales", horizon=3, lag_count=3, time_column="date")
    assert shuffled_result["forecast"] == ordered_result["forecast"]
