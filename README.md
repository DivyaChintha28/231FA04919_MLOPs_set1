# Student Performance Prediction – MLOps (Set 1)

Dataset: `data/set1_student_performance.csv` (500 rows, 6 columns).  
Target: `result` (`pass` / `fail`).  
Target encoding: `pass=0`, `fail=1` so the positive class represents students at risk.

## Project stages
1. EDA and preprocessing
2. Logistic Regression and Random Forest training/evaluation
3. MLflow experiment tracking
4. Local workflow orchestration with Prefect
5. GitHub Actions CI and FastAPI + Docker deployment

## Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Execute tasks
```powershell
python src/eda.py
python src/train.py
```
Open MLflow UI in a second terminal:
```powershell
mlflow ui --backend-store-uri ./mlruns --port 5000
```
Open http://127.0.0.1:5000 to compare model runs.

Run orchestration:
```powershell
python src/pipeline.py
```
This uses Prefect tasks/flow locally; it does not require a Kubeflow cluster.

Run tests:
```powershell
pytest -q
```

## FastAPI
```powershell
uvicorn api.app:app --reload
```
Open http://127.0.0.1:8000/docs

Example request:
```json
{
  "study_hours": 2,
  "attendance_pct": 55,
  "assignment_score": 40,
  "internal_marks": 45,
  "internet_access": "yes"
}
```

## Docker
```powershell
docker build -t student-performance-api:v1 .
docker run --name student-api -p 8000:8000 student-performance-api:v1
```
Test `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/docs`.

## GitHub
Create an empty GitHub repository, then:
```powershell
git init
git add .
git commit -m "Student performance MLOps Set 1"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```
GitHub Actions runs syntax checks and pytest on pushes and pull requests.

## Initial held-out test results
See `artifacts/metrics.json` for the actual run metrics and confusion matrices.
Model selection uses macro F1 to account for both pass and fail classes, rather than accuracy alone.

## Notes
- The uploaded dataset has no missing values and no duplicate rows.
- The pass class is a small minority (35 of 500 records), so class-specific and macro metrics matter.
- The initial test split contains only seven pass examples. Treat metrics as a baseline; use repeated stratified cross-validation for a more stable estimate before real deployment.
- The API returns a model prediction, not a guaranteed academic outcome. Use it as decision support, not as an automatic punitive decision.
