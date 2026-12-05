import json
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from data_preprocessing import load_data, split_features_target, build_preprocessor

RANDOM_STATE = 42

def build_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                               min_samples_leaf=2, random_state=RANDOM_STATE)
    }

def train_and_evaluate(data_path="data/set1_student_performance.csv"):
    df = load_data(data_path)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    Path("models").mkdir(exist_ok=True)
    Path("artifacts").mkdir(exist_ok=True)
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("Student_Performance_Set1")

    rows, fitted = [], {}
    for name, estimator in build_models().items():
        pipe = Pipeline([("preprocessor", build_preprocessor(X_train)),
                         ("classifier", estimator)])
        with mlflow.start_run(run_name=name):
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
            macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
                y_test, pred, average="macro", zero_division=0
            )
            metrics = {
                "accuracy": float(accuracy_score(y_test, pred)),
                "precision_fail": float(precision_score(y_test, pred, pos_label=1, zero_division=0)),
                "recall_fail": float(recall_score(y_test, pred, pos_label=1, zero_division=0)),
                "f1_fail": float(f1_score(y_test, pred, pos_label=1, zero_division=0)),
                "macro_precision": float(macro_p),
                "macro_recall": float(macro_r),
                "macro_f1": float(macro_f1)
            }
            mlflow.log_param("model", name)
            mlflow.log_param("test_size", 0.2)
            mlflow.log_param("random_state", RANDOM_STATE)
            mlflow.log_param("positive_class", "fail")
            if name == "RandomForest":
                mlflow.log_param("n_estimators", 300)
                mlflow.log_param("class_weight", "balanced")
            else:
                mlflow.log_param("max_iter", 1000)
                mlflow.log_param("class_weight", "balanced")
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(pipe, artifact_path="model")
            rows.append({"model": name, **metrics,
                         "confusion_matrix": confusion_matrix(y_test, pred, labels=[0,1]).tolist()})
            fitted[name] = pipe
            print(name, metrics)
            print("Confusion matrix [true pass/fail rows, predicted pass/fail columns]:",
                  confusion_matrix(y_test, pred, labels=[0,1]).tolist())

    # Macro-F1 is used because both pass and fail outcomes matter.
    best = max(rows, key=lambda item: item["macro_f1"])
    joblib.dump(fitted[best["model"]], "models/best_model.pkl")
    Path("models/model_name.txt").write_text(best["model"], encoding="utf-8")
    report = {"selected_model": best["model"], "target_mapping": {"0":"pass","1":"fail"},
              "test_size":0.2, "random_state":RANDOM_STATE, "results":rows}
    Path("artifacts/metrics.json").write_text(json.dumps(report, indent=2))
    print("Selected model:", best["model"])
    return report

if __name__ == "__main__":
    train_and_evaluate()
