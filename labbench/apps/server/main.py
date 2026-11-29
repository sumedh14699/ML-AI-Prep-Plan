"""LabBench local server.

Runs "Code · local server" cells from lessons, plus a few demo endpoints.
Binds to 127.0.0.1 only. It executes Python code you send it, so never expose it to a network.

Start:  scripts\\server.ps1   (or: uvicorn main:app --host 127.0.0.1 --port 8765)
"""
from __future__ import annotations

import base64
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE / "workspace"
WORKSPACE.mkdir(exist_ok=True)
RUNNER = HERE / "runner.py"
ALLOWED_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173", "http://127.0.0.1:4173"]
ALLOWED_HOSTS = {"127.0.0.1", "localhost"}

app = FastAPI(title="LabBench local server", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-LabBench"],
)


@app.middleware("http")
async def guard(request: Request, call_next):
    # Defend against DNS rebinding and drive-by requests from other websites.
    host = (request.headers.get("host") or "").split(":")[0]
    if host not in ALLOWED_HOSTS:
        return JSONResponse({"error": "forbidden host"}, status_code=403)
    origin = request.headers.get("origin")
    if origin and origin not in ALLOWED_ORIGINS:
        return JSONResponse({"error": "forbidden origin"}, status_code=403)
    return await call_next(request)


# --------------------------------------------------------------------------- health / doctor
@app.get("/health")
def health():
    return {"ok": True, "python": platform.python_version(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}


PACKAGES = [
    "numpy", "pandas", "scikit-learn", "matplotlib", "torch", "torchvision", "transformers", "peft",
    "lancedb", "paho-mqtt", "onnxruntime", "ultralytics", "faster-whisper", "gymnasium",
    "stable-baselines3", "cryptography", "mlflow", "pyserial",
]


@app.get("/doctor")
def doctor():
    from importlib import metadata

    pkgs = {}
    for name in PACKAGES:  # metadata lookups are fast; importing heavy packages is not
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = None
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "python_ok": sys.version_info >= (3, 10),
        "packages": pkgs,
        "workspace": str(WORKSPACE),
    }
    info["cuda"] = None
    if pkgs.get("torch"):
        try:
            import torch  # type: ignore

            info["cuda"] = torch.cuda.is_available()
            info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        except Exception:
            pass
    try:
        import serial.tools.list_ports  # type: ignore

        info["serial_ports"] = [p.device for p in serial.tools.list_ports.comports()]
    except Exception:
        info["serial_ports"] = "install pyserial to list ports"
    try:
        import urllib.request

        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as r:
            info["ollama_models"] = [m["name"] for m in json.load(r).get("models", [])]
    except Exception:
        info["ollama_models"] = None
    return info


# --------------------------------------------------------------------------- code runner
class RunReq(BaseModel):
    code: str = Field(..., max_length=200_000)
    timeout: int = Field(180, ge=1, le=1800)


@app.post("/run")
def run(req: RunReq, request: Request):
    if request.headers.get("x-labbench") != "1":
        raise HTTPException(403, "missing X-LabBench header")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "cell.py"
        figdir = Path(tmp) / "figs"
        figdir.mkdir()
        src.write_text(req.code, encoding="utf-8")
        env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8", LABBENCH_FIGDIR=str(figdir))
        t0 = time.time()
        try:
            p = subprocess.run(
                [sys.executable, str(RUNNER), str(src)],
                cwd=str(WORKSPACE),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=req.timeout,
                env=env,
            )
            out, err, code, timed_out = p.stdout, p.stderr, p.returncode, False
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err, code, timed_out = f"Time limit of {req.timeout}s reached.", 1, True
        images = [base64.b64encode(f.read_bytes()).decode() for f in sorted(figdir.glob("*.png"))]
    return {
        "stdout": out[-100_000:],
        "stderr": err[-20_000:],
        "returncode": code,
        "timeout": timed_out,
        "images": images,
        "seconds": round(time.time() - t0, 2),
    }


# --------------------------------------------------------------------------- demo model API
_iris = None


def iris_model():
    global _iris
    if _iris is None:
        from sklearn.datasets import load_iris
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        X, y = load_iris(return_X_y=True)
        _iris = {
            "model": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X, y),
            "classes": ["setosa", "versicolor", "virginica"],
            "version": "iris-v1",
        }
    return _iris


class PredictReq(BaseModel):
    features: List[float] = Field(..., min_length=4, max_length=4, description="sepal len, sepal wid, petal len, petal wid (cm)")


@app.post("/predict")
def predict(req: PredictReq):
    if any(v < 0 or v > 20 for v in req.features):
        raise HTTPException(422, "feature values must be between 0 and 20 cm")
    b = iris_model()
    p = b["model"].predict_proba([req.features])[0]
    return {
        "class": b["classes"][int(p.argmax())],
        "probabilities": {c: round(float(v), 4) for c, v in zip(b["classes"], p)},
        "model_version": b["version"],
    }


# --------------------------------------------------------------------------- simulated IoT telemetry
@app.get("/sim/telemetry")
def sim_telemetry(hours: float = 24, step_s: int = 300, device: str = "zone1", seed: int = 1):
    """Simulated greenhouse readings for dashboard practice."""
    rnd = random.Random(seed)
    now = int(time.time())
    n = int(hours * 3600 / step_s)
    soil = 60.0
    rows = []
    for i in range(n):
        ts = now - (n - i) * step_s
        hour = (ts % 86400) / 3600
        temp = 22 + 6 * math.sin((hour - 9) / 24 * 2 * math.pi) + rnd.gauss(0, 0.4)
        soil -= 0.08 + max(0, temp - 24) * 0.01
        watered = soil < 30
        if watered:
            soil += 35
        rows.append({
            "ts": ts,
            "device": device,
            "temperature": round(temp, 2),
            "humidity": round(60 - (temp - 22) * 2 + rnd.gauss(0, 1.5), 1),
            "soil": round(soil + rnd.gauss(0, 0.8), 1),
            "watered": watered,
        })
    return {"device": device, "step_s": step_s, "readings": rows}


@app.get("/")
def root():
    return {"name": "LabBench local server", "endpoints": ["/health", "/doctor", "/run", "/predict", "/sim/telemetry", "/docs"]}
