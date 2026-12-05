from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best_model.pkl"
if not MODEL_PATH.exists():
    raise RuntimeError("Model not found. Run: python src/train.py")
model = joblib.load(MODEL_PATH)

app = FastAPI(title="Student Performance Prediction API",
              description="Predicts pass/fail and flags students at risk of failing.",
              version="1.0.0")

class StudentInput(BaseModel):
    study_hours: float = Field(..., ge=0, le=24)
    attendance_pct: float = Field(..., ge=0, le=100)
    assignment_score: float = Field(..., ge=0, le=100)
    internal_marks: float = Field(..., ge=0, le=100)
    internet_access: str = Field(..., pattern="^(yes|no|Yes|No|YES|NO)$")

@app.get("/")
def home():
    return {"message": "Student Performance API is running", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": MODEL_PATH.exists()}

@app.post("/predict")
def predict(student: StudentInput):
    try:
        row = pd.DataFrame([student.model_dump()])
        prediction = int(model.predict(row)[0])
        probabilities = model.predict_proba(row)[0]
        fail_probability = float(probabilities[list(model.classes_).index(1)])
        return {
            "prediction": "fail" if prediction == 1 else "pass",
            "at_risk": bool(prediction == 1),
            "fail_probability": round(fail_probability, 4),
            "recommendation": "Arrange academic support and monitor progress."
                if prediction == 1 else "Continue regular academic monitoring."
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
