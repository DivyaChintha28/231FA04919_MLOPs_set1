from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "result"

def load_data(path="data/set1_student_performance.csv"):
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"Required target column '{TARGET}' not found")
    return df

def inspect_data(df):
    return {
        "shape": list(df.shape),
        "dtypes": {k: str(v) for k, v in df.dtypes.items()},
        "missing_values": {k: int(v) for k, v in df.isna().sum().items()},
        "duplicates": int(df.duplicated().sum()),
        "target_distribution": {str(k): int(v) for k, v in df[TARGET].value_counts(dropna=False).items()}
    }

def split_features_target(df):
    X = df.drop(columns=[TARGET]).copy()
    # Positive class 1 means FAIL: the at-risk group.
    y = df[TARGET].astype(str).str.strip().str.lower().map({"pass": 0, "fail": 1})
    if y.isna().any():
        raise ValueError("Target 'result' must contain only pass/fail values")
    return X, y.astype(int)

def build_preprocessor(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ])
