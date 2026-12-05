"""Local Prefect orchestration: EDA -> model training/tracking -> validation."""
import json
import subprocess
import sys
from pathlib import Path
from prefect import flow, task

@task(name="Data loading and EDA")
def data_loading_eda():
    subprocess.run([sys.executable, "src/eda.py"], check=True)

@task(name="Preprocessing, training and MLflow tracking")
def train_models():
    subprocess.run([sys.executable, "src/train.py"], check=True)

@task(name="Model evaluation validation")
def validate_results():
    report = json.loads(Path("artifacts/metrics.json").read_text())
    assert len(report["results"]) == 2
    assert report["selected_model"] in {"LogisticRegression", "RandomForest"}
    print("Pipeline validation passed. Selected:", report["selected_model"])

@flow(name="Student Performance MLOps Pipeline")
def student_performance_pipeline():
    data_loading_eda()
    train_models()
    validate_results()

if __name__ == "__main__":
    student_performance_pipeline()
