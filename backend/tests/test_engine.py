import pandas as pd

from app.ml.engine import (
    detect_problem_type,
    profile_dataset,
    quality_score,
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


def test_problem_detection_requires_target_continuity():
    numeric = pd.DataFrame({"target": [0, 1, 0, 1, 0, 1]})
    categorical = pd.DataFrame({"target": ["red", "blue", "red", "green"]})
    problem, _ = detect_problem_type(numeric, "target")
    assert problem == "binary_classification"
    problem, _ = detect_problem_type(categorical, "target")
    assert problem == "multiclass_classification"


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
