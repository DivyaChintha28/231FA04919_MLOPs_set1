import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_preprocessing import load_data, split_features_target, build_preprocessor

def test_dataset_and_target():
    df = load_data("data/set1_student_performance.csv")
    assert df.shape == (500, 6)
    X, y = split_features_target(df)
    assert len(X) == len(y) == 500
    assert set(y.unique()) == {0, 1}

def test_preprocessor_fits():
    df = load_data("data/set1_student_performance.csv")
    X, y = split_features_target(df)
    prep = build_preprocessor(X)
    transformed = prep.fit_transform(X, y)
    assert transformed.shape[0] == 500
