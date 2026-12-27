# ML Prediction API - FastAPI

A production-style ML serving API: trains a scikit-learn model on startup data, validates inputs with Pydantic, and serves predictions with confidence and a health endpoint.

## Endpoints
- `GET /health` - service and model status
- `POST /predict` - send features, get prediction and probability
- `GET /docs` - interactive Swagger UI (built into FastAPI)

## Example
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```

## Tech stack
Python, FastAPI, Pydantic, scikit-learn, Uvicorn

## Run
```bash
pip install -r requirements.txt
uvicorn app:app --reload
```
Then open http://127.0.0.1:8000/docs

## Features
- Input validation with clear error responses
- Prediction probability returned with the label
- Model trained in code, no external file needed to demo
- Clean structure ready to swap in a real dataset/model

Author: Pavish Kumar - B.Sc AI/ML 2027, Chennai
