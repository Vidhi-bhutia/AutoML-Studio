from pathlib import Path

from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris


base = Path(__file__).resolve().parent

datasets = {
    "iris.csv": load_iris(as_frame=True).frame,
    "breast_cancer.csv": load_breast_cancer(as_frame=True).frame,
    "diabetes.csv": load_diabetes(as_frame=True).frame,
}

for filename, frame in datasets.items():
    frame.to_csv(base / filename, index=False)
    print(f"Wrote {filename}: {len(frame)} rows")
