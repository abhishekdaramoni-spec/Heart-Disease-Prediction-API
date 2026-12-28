from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_home():
    response = client.get("/")
    assert response.status_code == 200

def test_missing_input():
    response = client.post("/predict", json={})
    assert response.status_code == 422

def test_prediction():
    sample = {
        "Age": 55,
        "RestingBP": 130,
        "Cholesterol": 240,
        "FastingBS": 0,
        "MaxHR": 150,
        "Oldpeak": 1.5,
        "Sex_M": 1,
        "ChestPainType_ATA": 0,
        "ChestPainType_NAP": 1,
        "ChestPainType_TA": 0,
        "RestingECG_Normal": 1,
        "RestingECG_ST": 0,
        "ExerciseAngina_Y": 0,
        "ST_Slope_Flat": 0,
        "ST_Slope_Up": 1
    }

    response = client.post("/predict", json=sample)

    assert response.status_code == 200
    assert response.json()["prediction"] in [0, 1]
    assert "probability" in response.json()
