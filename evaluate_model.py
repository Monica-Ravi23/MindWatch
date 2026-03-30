import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report, ConfusionMatrixDisplay

MODEL_PATH = "models/model.pkl"
VECTORIZER_PATH = "models/vectorizer.pkl"

TEST_PATH = "data/processed/test_processed.csv"
VAL_PATH = "data/processed/val_processed.csv"

OUTPUT_DIR = "outputs"
REPORT_PATH = os.path.join(OUTPUT_DIR, "classification_report.txt")
CM_PATH = os.path.join(OUTPUT_DIR, "confusion_matrix.png")


def evaluate_split(name: str, df: pd.DataFrame, model, vectorizer) -> str:
    if df.empty:
        return f"{name} dataset is empty.\n"

    X = df["text"]
    y_true = df["label"]

    X_vec = vectorizer.transform(X)
    y_pred = model.predict(X_vec)

    report = classification_report(y_true, y_pred)
    result = f"{'=' * 20} {name.upper()} REPORT {'=' * 20}\n{report}\n"
    return result


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    test_df = pd.read_csv(TEST_PATH)
    val_df = pd.read_csv(VAL_PATH)

    test_report = evaluate_split("test", test_df, model, vectorizer)
    val_report = evaluate_split("validation", val_df, model, vectorizer)

    full_report = test_report + "\n" + val_report

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(full_report)

    print(full_report)
    print(f"Saved classification report to: {REPORT_PATH}")

    if not test_df.empty:
        X_test = vectorizer.transform(test_df["text"])
        y_test = test_df["label"]

        disp = ConfusionMatrixDisplay.from_estimator(
            model,
            X_test,
            y_test,
            xticks_rotation=45
        )
        plt.tight_layout()
        plt.savefig(CM_PATH)
        plt.close()
        print(f"Saved confusion matrix to: {CM_PATH}")


if __name__ == "__main__":
    main()