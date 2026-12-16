import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = "model.joblib"
FEATURE_COLS = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]

app = FastAPI(title="CNC Machine Failure Prediction API")
model = joblib.load(MODEL_PATH)


class MachineInput(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float


@app.get("/")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
def predict(data: MachineInput):
    df = pd.DataFrame([data.model_dump()])[FEATURE_COLS]
    pred = int(model.predict(df)[0])
    prob = float(model.predict_proba(df)[0][1])
    return {
        "machine_failure": pred,
        "failure_probability": prob,
    }
