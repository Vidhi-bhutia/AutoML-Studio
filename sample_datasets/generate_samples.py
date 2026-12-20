from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine
from sklearn.datasets import make_blobs


base = Path(__file__).resolve().parent
base.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

datasets = {
    "iris.csv": load_iris(as_frame=True).frame,
    "breast_cancer.csv": load_breast_cancer(as_frame=True).frame,
    "diabetes.csv": load_diabetes(as_frame=True).frame,
    "wine.csv": load_wine(as_frame=True).frame,
}

rows = 700
tenure = rng.integers(1, 73, size=rows)
charges = np.clip(rng.normal(72, 24, size=rows), 18, 160)
support_calls = rng.poisson(1.2, size=rows)
contract = rng.choice(["monthly", "annual", "two_year"], size=rows, p=[0.58, 0.27, 0.15])
payment = rng.choice(["card", "bank_transfer", "electronic_check"], size=rows)
internet = rng.choice(["fiber", "dsl", "none"], size=rows, p=[0.48, 0.38, 0.14])
logit = (
    -1.1
    - 0.025 * tenure
    + 0.018 * (charges - 70)
    + 0.48 * support_calls
    + 1.15 * (contract == "monthly")
    - 0.65 * (contract == "two_year")
    + 0.4 * (payment == "electronic_check")
)
churn_probability = 1 / (1 + np.exp(-logit))
datasets["customer_churn_synthetic.csv"] = pd.DataFrame({
    "tenure_months": tenure,
    "monthly_charges": charges.round(2),
    "support_calls_90d": support_calls,
    "contract_type": contract,
    "payment_method": payment,
    "internet_service": internet,
    "churn": rng.binomial(1, churn_probability),
})

rows = 700
area = np.clip(rng.normal(1550, 520, rows), 450, 4200)
bedrooms = np.clip(np.round(area / 520 + rng.normal(0.7, 0.8, rows)), 1, 7).astype(int)
bathrooms = np.clip(np.round(bedrooms * 0.65 + rng.normal(0.2, 0.55, rows), 1), 1, 5)
age = rng.integers(0, 80, rows)
distance = np.clip(rng.gamma(2.2, 3.2, rows), 0.2, 35)
neighborhood = rng.choice(["urban", "suburban", "rural"], rows, p=[0.32, 0.52, 0.16])
neighborhood_value = pd.Series(neighborhood).map({"urban": 42000, "suburban": 18000, "rural": -12000}).to_numpy()
price = (
    65000 + area * 185 + bedrooms * 14000 + bathrooms * 19000 - age * 950
    - distance * 1900 + neighborhood_value + rng.normal(0, 36000, rows)
)
datasets["house_prices_synthetic.csv"] = pd.DataFrame({
    "living_area_sqft": area.round(0).astype(int),
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "home_age_years": age,
    "distance_to_center_km": distance.round(1),
    "neighborhood": neighborhood,
    "sale_price": price.round(0).astype(int),
})

blob_features, _ = make_blobs(
    n_samples=600,
    centers=[(32, 25), (85, 78), (30, 82), (80, 28)],
    cluster_std=[8, 10, 9, 7],
    random_state=42,
)
datasets["customer_segments_unlabeled.csv"] = pd.DataFrame({
    "annual_income_k": blob_features[:, 0].round(1),
    "spending_score": np.clip(blob_features[:, 1], 1, 100).round(1),
    "visits_per_month": np.clip(blob_features[:, 1] / 12 + rng.normal(1.5, 1, 600), 0, 12).round(1),
})

normal_count = 900
anomaly_count = 35
normal_transactions = np.column_stack([
    rng.lognormal(mean=3.5, sigma=0.55, size=normal_count),
    rng.exponential(scale=8, size=normal_count),
    rng.poisson(1.2, size=normal_count),
    rng.integers(30, 2400, size=normal_count),
])
anomalous_transactions = np.column_stack([
    rng.lognormal(mean=6.1, sigma=0.5, size=anomaly_count),
    rng.uniform(120, 1200, size=anomaly_count),
    rng.integers(8, 35, size=anomaly_count),
    rng.integers(1, 90, size=anomaly_count),
])
transactions = np.vstack([normal_transactions, anomalous_transactions])
rng.shuffle(transactions)
datasets["transactions_unlabeled.csv"] = pd.DataFrame(
    transactions,
    columns=["amount", "distance_from_usual_km", "transactions_last_hour", "account_age_days"],
).round(2)

periods = 156
dates = pd.date_range("2023-01-01", periods=periods, freq="W")
week = np.arange(periods)
sales = 420 + 1.8 * week + 95 * np.sin(2 * np.pi * week / 52) + rng.normal(0, 34, periods)
promotion = ((week % 13) == 0).astype(int)
sales += promotion * 85
datasets["retail_sales_timeseries_synthetic.csv"] = pd.DataFrame({
    "week_start": dates,
    "sales": sales.round(2),
    "promotion": promotion,
})

for filename, frame in datasets.items():
    frame.to_csv(base / filename, index=False)
    print(f"Wrote {filename}: {len(frame)} rows, {len(frame.columns)} columns")
