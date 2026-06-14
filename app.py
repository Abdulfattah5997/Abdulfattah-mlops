from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator
import pandas as pd
import joblib

app = FastAPI(title="Diabetes Prediction API", version="1.0")

# Load model and training columns
model = joblib.load("diabetes_model.pkl")
training_columns = joblib.load("training_columns.pkl")

class PatientData(BaseModel):
    age: float
    urea: float
    cr: float
    hba1c: float
    chol: float
    tg: float
    hdl: float
    ldl: float
    vldl: float
    bmi: float
    gender: str

    @field_validator('gender')
    @classmethod
    def validate_gender(cls, v):
        if v.upper() not in ['M', 'F']:
            raise ValueError("Gender must be 'M' or 'F'")
        return v.upper()

@app.get("/")
def health_check():
    return {"status": "API is running"}

@app.post("/predict")
def predict(data: PatientData):
    # Build input dict
    input_dict = {
        'AGE': data.age,
        'Urea': data.urea,
        'Cr': data.cr,
        'HbA1c': data.hba1c,
        'Chol': data.chol,
        'TG': data.tg,
        'HDL': data.hdl,
        'LDL': data.ldl,
        'VLDL': data.vldl,
        'BMI': data.bmi,
        'Gender': data.gender
    }
    df = pd.DataFrame([input_dict])

    # One-hot encode gender
    df = pd.get_dummies(df, columns=['Gender'])

    # Align with training columns
    for col in training_columns:
        if col not in df.columns:
            df[col] = False
    df = df[training_columns]

    prediction = model.predict(df)[0]
    label_map = {0: "Non-Diabetic", 1: "Pre-Diabetic", 2: "Diabetic"}
    result = label_map.get(int(prediction), "Unknown")

    return {"prediction": result, "code": int(prediction)}
