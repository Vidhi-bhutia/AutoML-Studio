from app.ml.engine import train_time_series, train_unsupervised
from app.workers.celery_app import celery_app


@celery_app.task(bind=True)
def unsupervised_training_task(self, dataset_path: str, algorithm: str, k: int, contamination: float):
    from app.ml.engine import read_dataset

    self.update_state(state="PROGRESS", meta={"stage": "loading_data"})
    result = train_unsupervised(read_dataset(dataset_path), algorithm, k, contamination)
    return result


@celery_app.task(bind=True)
def time_series_training_task(self, dataset_path: str, value_column: str, horizon: int, lag_count: int):
    from app.ml.engine import read_dataset

    self.update_state(state="PROGRESS", meta={"stage": "building_lag_features"})
    result = train_time_series(read_dataset(dataset_path), value_column, horizon, lag_count)
    return result
