import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train import train_and_evaluate

def test_both_models_train_and_metrics_are_valid():
    report = train_and_evaluate()
    assert len(report["results"]) == 2
    for row in report["results"]:
        for metric in ["accuracy", "precision_fail", "recall_fail", "f1_fail", "macro_f1"]:
            assert 0.0 <= row[metric] <= 1.0
    # Avoid accuracy-only validation on this imbalanced dataset.
    assert report["selected_model"] in {"LogisticRegression", "RandomForest"}
