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
    deleted = client.delete(f"/projects/{project_id}", headers=headers)
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True}
    assert client.get(f"/projects/{project_id}", headers=headers).status_code == 404
