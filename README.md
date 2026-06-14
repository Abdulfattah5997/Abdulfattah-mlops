# Diabetes Prediction System — MLOps SP26 Assignment 1

**Student:** Abdul Fattaah  
**Course:** MLOps SP26  

## Project Description
A Machine Learning-based Diabetes Prediction System built using Python, FastAPI, and Scikit-learn.  
It predicts whether a patient is **Non-Diabetic**, **Pre-Diabetic**, or **Diabetic** based on medical attributes.

---

## Setup Instructions

### 1. Clone the Repository
```bash
git clone <your-repo-link>
cd assignment
```

### 2. Create Virtual Environment
```bash
python -m venv venv
```

### 3. Activate Virtual Environment
**Windows:**
```bash
venv\Scripts\activate
```
**Linux / macOS:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Run the FastAPI Server
```bash
uvicorn app:app --reload
```
- Server: http://localhost:8000  
- Swagger UI: http://localhost:8000/docs

---

## Example cURL Commands

### Test 1 — Diabetic Patient
```bash
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d "{\"age\": 65, \"urea\": 7.5, \"cr\": 52.0, \"hba1c\": 11.2, \"chol\": 6.1, \"tg\": 2.8, \"hdl\": 0.9, \"ldl\": 3.5, \"vldl\": 1.2, \"bmi\": 32.5, \"gender\": \"M\"}"
```

### Test 2 — Non-Diabetic Patient
```bash
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d "{\"age\": 28, \"urea\": 4.2, \"cr\": 48.0, \"hba1c\": 5.1, \"chol\": 4.0, \"tg\": 1.2, \"hdl\": 1.8, \"ldl\": 2.1, \"vldl\": 0.6, \"bmi\": 22.0, \"gender\": \"F\"}"
```

### Test 3 — Invalid Gender (Validation Error)
```bash
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d "{\"age\": 45, \"urea\": 5.0, \"cr\": 50.0, \"hba1c\": 6.0, \"chol\": 5.0, \"tg\": 1.5, \"hdl\": 1.2, \"ldl\": 2.5, \"vldl\": 0.8, \"bmi\": 25.0, \"gender\": \"X\"}"
```

### Test 4 — Missing Fields (Validation Error)
```bash
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d "{\"age\": 50, \"urea\": 5.0, \"cr\": 50.0}"
```

---

## Model Performance Comparison

| Model               | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) |
|---------------------|:------------:|:-------------:|:----------:|:------------:|
| Logistic Regression | 94.06        | 93.67         | 94.06      | 93.81        |
| SVM                 | 84.82        | 71.94         | 84.82      | 77.85        |
| Decision Tree       | **98.68**    | **98.68**     | **98.68**  | **98.67**    |
| Random Forest       | 98.02        | 98.04         | 98.02      | 97.93        |
| KNN                 | 90.43        | 91.60         | 90.43      | 90.93        |

✅ **Best Model:** Decision Tree Classifier (98.68% Accuracy)

---

## Tech Stack
- Python 3.10+
- FastAPI + Uvicorn
- Scikit-learn
- Pandas & NumPy
- Matplotlib & Seaborn
- Joblib

## Deliverables
- `data_model.ipynb` — Jupyter notebook (EDA + model training)
- `app.py` — FastAPI application
- `diabetes_model.pkl` — Saved best model
- `training_columns.pkl` — Saved training column names
- `requirements.txt` — Dependencies
- `README.md` — This file
- `screenshots/` — cURL test screenshots
