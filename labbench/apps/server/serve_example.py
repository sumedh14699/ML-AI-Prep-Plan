"""Stand-alone model service from the 'Serve a model behind an API' lesson.

Run:  uvicorn serve_example:app --port 8800
Test: curl -X POST http://127.0.0.1:8800/predict -H "Content-Type: application/json" -d "{\"features\": [5.9, 3.0, 5.1, 1.8]}"
"""
from typing import List

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ARTIFACT = "iris.joblib"


def train_and_save():
    X, y = load_iris(return_X_y=True)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X, y)
    joblib.dump({"model": model, "version": "iris-v1", "classes": load_iris().target_names.tolist()}, ARTIFACT)


try:
    bundle = joblib.load(ARTIFACT)
except FileNotFoundError:
    train_and_save()
    bundle = joblib.load(ARTIFACT)

app = FastAPI(title="Iris API")


class Req(BaseModel):
    features: List[float] = Field(..., min_length=4, max_length=4)


@app.post("/predict")
def predict(r: Req):
    if any(v < 0 or v > 20 for v in r.features):
        raise HTTPException(422, "feature values must be between 0 and 20 cm")
    p = bundle["model"].predict_proba([r.features])[0]
    return {
        "class": bundle["classes"][int(p.argmax())],
        "probabilities": dict(zip(bundle["classes"], [round(float(x), 3) for x in p])),
        "model_version": bundle["version"],
    }
