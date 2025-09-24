from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os
from typing import List

from src.utils import load_latest_artifacts, ensure_nltk

app = FastAPI(title="Fake News Detection API")

class PredictRequest(BaseModel):
    texts: List[str]

class PredictResponse(BaseModel):
    labels: List[str]
    probabilities: List[List[float]]

@app.on_event("startup")
async def _startup():
    ensure_nltk()

@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    artifacts = load_latest_artifacts()
    preproc = artifacts["preprocessor"]
    fe = artifacts["feature_extractor"]
    clf = artifacts["model"]
    label_rev = artifacts["label_mapping_rev"]
    X = fe.transform(preproc(req.texts))
    probs = clf.predict_proba(X)
    labels_idx = probs.argmax(axis=1)
    labels = [label_rev.get(int(i), str(int(i))) for i in labels_idx]
    return PredictResponse(labels=labels, probabilities=probs.tolist())
