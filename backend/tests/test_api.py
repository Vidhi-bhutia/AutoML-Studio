import csv
import io

from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_registration_project_and_dataset_workflow():
    email = "test@example.com"
    registration = client.post("/auth/register", json={
        "email": email, "name": "Test User", "password": "password123"
    })
    assert registration.status_code in (200, 409)
    login = client.post("/auth/login", json={"email": email, "password": "password123"})
    assert login.status_code == 200
    token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    project = client.post("/projects", headers=headers, json={"name": "Iris test", "description": ""})
    assert project.status_code == 200
    project_id = project.json()["id"]
    catalog = client.get("/sample-datasets", headers=headers)
    assert catalog.status_code == 200
    assert any(item["slug"] == "customer-churn" for item in catalog.json())
    imported = client.post(f"/projects/{project_id}/sample-datasets/iris", headers=headers)
    assert imported.status_code == 200
    assert imported.json()["rows"] == 150
    assert imported.json()["recommended_target"] == "target"
    recommendation = client.get(
        f"/datasets/{imported.json()['id']}/recommendation", headers=headers
    )
    assert recommendation.status_code == 200
    assert recommendation.json()["workflow"] == "classification"
    assert recommendation.json()["target"] == "target"

    transactions = client.post(
        f"/projects/{project_id}/sample-datasets/transactions", headers=headers
    ).json()
    query = (
        f"project_id={project_id}&dataset_id={transactions['id']}"
        "&algorithm=isolation_forest"
    )
    anomaly = client.post(f"/training/unsupervised?{query}", headers=headers).json()
    anomaly_export = client.get(
        f"/training/unsupervised/export?{query}", headers=headers
    )
    anomaly_rows = list(csv.DictReader(io.StringIO(anomaly_export.text)))
    assert anomaly_export.status_code == 200
    assert len(anomaly_rows) == anomaly["flagged_samples"]
    assert "automl_source_row" in anomaly_rows[0]
    assert "automl_anomaly_score" in anomaly_rows[0]

    segments = client.post(
        f"/projects/{project_id}/sample-datasets/customer-segments", headers=headers
    ).json()
    query = f"project_id={project_id}&dataset_id={segments['id']}&algorithm=kmeans&k=3"
    clustering = client.post(f"/training/unsupervised?{query}", headers=headers)
    assert clustering.status_code == 200
    cluster_export = client.get(
        f"/training/unsupervised/export?{query}", headers=headers
    )
    cluster_rows = list(csv.DictReader(io.StringIO(cluster_export.text)))
    assert cluster_export.status_code == 200
    assert len(cluster_rows) == segments["rows"]
    assert "automl_cluster" in cluster_rows[0]

    analysis_runs = client.get(
        f"/analysis-runs?project_id={project_id}", headers=headers
    )
    assert analysis_runs.status_code == 200
    assert {run["problem_type"] for run in analysis_runs.json()} == {
        "anomaly_detection",
        "clustering",
    }

    deleted = client.delete(f"/projects/{project_id}", headers=headers)
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True}
    assert client.get(f"/projects/{project_id}", headers=headers).status_code == 404
