"""Run with:  .venv\\Scripts\\python -m pytest test_server.py -q"""
from fastapi.testclient import TestClient

from main import app

c = TestClient(app, base_url="http://127.0.0.1:8765")
H = {"X-LabBench": "1"}


def test_health():
    assert c.get("/health").json()["ok"] is True


def test_run_prints_and_plots():
    r = c.post("/run", json={"code": "import matplotlib.pyplot as plt\nprint(1 + 1)\nplt.plot([1, 2])"}, headers=H).json()
    assert r["stdout"].strip() == "2" and r["returncode"] == 0 and len(r["images"]) == 1


def test_run_reports_errors():
    r = c.post("/run", json={"code": "raise ValueError('boom')"}, headers=H).json()
    assert r["returncode"] != 0 and "boom" in r["stderr"]


def test_run_requires_header():
    assert c.post("/run", json={"code": "print(1)"}).status_code == 403


def test_foreign_origin_blocked():
    assert c.get("/health", headers={"Origin": "https://evil.example"}).status_code == 403


def test_timeout():
    r = c.post("/run", json={"code": "import time\ntime.sleep(5)", "timeout": 1}, headers=H).json()
    assert r["timeout"] is True


def test_predict():
    r = c.post("/predict", json={"features": [5.9, 3.0, 5.1, 1.8]}).json()
    assert r["class"] in {"setosa", "versicolor", "virginica"}
    assert c.post("/predict", json={"features": [1, 2]}).status_code == 422


def test_sim():
    assert len(c.get("/sim/telemetry?hours=1&step_s=60").json()["readings"]) == 60
