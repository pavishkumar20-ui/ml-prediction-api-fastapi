"""ML Prediction API with FastAPI.

Trains a RandomForest on the Iris dataset at startup and serves
validated predictions. Run: uvicorn app:app --reload
Docs: http://127.0.0.1:8000/docs
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

app = FastAPI(title="ML Prediction API", version="1.0.0")

_data = load_iris()
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(_data.data, _data.target)
LABELS = list(_data.target_names)


class Features(BaseModel):
    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)


@app.get("/health")
def health():
    return {"status": "ok", "model": "RandomForestClassifier", "labels": LABELS}


@app.post("/predict")
def predict(features: Features):
    row = [[features.sepal_length, features.sepal_width,
            features.petal_length, features.petal_width]]
    probabilities = model.predict_proba(row)[0]
    best = int(probabilities.argmax())
    return {"prediction": LABELS[best],
            "probability": round(float(probabilities[best]), 4),
            "all_probabilities": {label: round(float(p), 4)
                                  for label, p in zip(LABELS, probabilities)}}
