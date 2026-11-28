import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from inference import predict

app=FastAPI(title="MLTantra local inference")
class Input(BaseModel):
    rows:list[dict]

@app.get("/health")
def health():
    return {"model_exists":os.path.isfile(os.getenv("ML_MODEL_PATH","model.joblib"))}

@app.post("/predict")
def prediction(body:Input):
    if not 1<=len(body.rows)<=1000: raise HTTPException(400,"Provide 1–1000 rows.")
    try:
        # Only load bundles generated and trusted by the local operator.
        bundle=joblib.load(os.getenv("ML_MODEL_PATH","model.joblib"))
        return {"predictions":predict(bundle,pd.DataFrame(body.rows)).tolist()}
    except FileNotFoundError: raise HTTPException(503,"Model bundle not installed.")
    except ValueError as exc: raise HTTPException(400,str(exc))
