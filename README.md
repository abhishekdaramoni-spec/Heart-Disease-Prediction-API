# Heart Disease Prediction API

## Project Overview
A machine learning REST API that predicts heart disease using a trained KNN model.

## Technologies Used
- Python
- Scikit-learn
- FastAPI
- Docker
- Pytest

## Model
K-Nearest Neighbors (KNN)

## API Endpoints
- GET / : Check API status
- POST /predict : Generate prediction

## Project Files
- app.py
- KNN_heart.pkl
- scaler.pkl
- columns.pkl
- Dockerfile
- requirements.txt
- test_api.py

## Run the API
uvicorn app:app --host 0.0.0.0 --port 8000

## Run Tests
pytest test_api.py -v

## Test Results
3 unit tests passed successfully.

## Docker Commands
docker build -t heart-api .
docker run -p 8000:8000 heart-api

## Disclaimer
This project is for educational purposes only.
