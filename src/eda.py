import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from data_preprocessing import load_data, inspect_data

def main():
    df = load_data()
    Path("artifacts").mkdir(exist_ok=True)
    report = inspect_data(df)
    Path("artifacts/eda_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    plt.figure(figsize=(6,4))
    sns.countplot(data=df, x="result", order=["pass", "fail"])
    plt.title("Student Pass/Fail Distribution")
    plt.tight_layout()
    plt.savefig("artifacts/pass_fail_distribution.png")
    plt.close()

    plt.figure(figsize=(7,4))
    sns.boxplot(data=df, x="result", y="study_hours", order=["pass", "fail"])
    plt.title("Study Hours by Academic Result")
    plt.tight_layout()
    plt.savefig("artifacts/study_hours_vs_result.png")
    plt.close()

if __name__ == "__main__":
    main()
