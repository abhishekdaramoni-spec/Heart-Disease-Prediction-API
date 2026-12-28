from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Heart Disease Prediction API")

model = joblib.load("/content/KNN_heart.pkl")
scaler = joblib.load("/content/scaler.pkl")
columns = joblib.load("/content/columns.pkl")

@app.get("/")
def home():
    return {"message": "Heart Disease API is running"}

class HeartInput(BaseModel):
    Age: float
    RestingBP: float
    Cholesterol: float
    FastingBS: int
    MaxHR: float
    Oldpeak: float
    Sex_M: int
    ChestPainType_ATA: int
    ChestPainType_NAP: int
    ChestPainType_TA: int
    RestingECG_Normal: int
    RestingECG_ST: int
    ExerciseAngina_Y: int
    ST_Slope_Flat: int
    ST_Slope_Up: int

@app.post("/predict")
def predict(data: HeartInput):
    df = pd.DataFrame([data.model_dump()])
    df = df[columns]

    scaled = scaler.transform(df)

    prediction = model.predict(scaled)[0]
    probability = model.predict_proba(scaled)[0]

    return {
        "prediction": int(prediction),
        "probability": {
            str(cls): float(prob)
            for cls, prob in zip(model.classes_, probability)
        }
    }
