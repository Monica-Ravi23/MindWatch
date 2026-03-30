import os
import pandas as pd

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"

LABEL_MAP = {
    "sadness": "depression",
    "fear": "anxiety",
    "anger": "stress",
    "joy": "neutral"
}

VALID_LABELS = set(LABEL_MAP.keys())


def parse_line(line: str):
    line = line.strip()
    if not line:
        return None

    # Prefer splitting from the right once, so commas/semicolons inside text cause less trouble
    if ";" in line:
        parts = line.rsplit(";", 1)
    elif "," in line:
        parts = line.rsplit(",", 1)
    else:
        return None

    if len(parts) != 2:
        return None

    text, label = parts
    text = text.strip()
    label = label.strip().lower()

    if not text or not label:
        return None

    return text, label


def load_text_file(file_path: str) -> pd.DataFrame:
    rows = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            parsed = parse_line(line)
            if parsed is None:
                continue
            text, label = parsed
            rows.append({"text": text, "label": label})

    return pd.DataFrame(rows)


def clean_and_map(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    df = df.copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    df = df[df["label"].isin(VALID_LABELS)]
    df["label"] = df["label"].map(LABEL_MAP)

    df = df.dropna()
    df = df[df["text"] != ""]
    df = df.drop_duplicates()

    return df


def process_split(input_name: str, output_name: str) -> pd.DataFrame:
    input_path = os.path.join(RAW_DIR, input_name)
    output_path = os.path.join(PROCESSED_DIR, output_name)

    df = load_text_file(input_path)
    df = clean_and_map(df)
    df.to_csv(output_path, index=False)

    print(f"Processed {input_name}: {df.shape}")
    if not df.empty:
        print(df['label'].value_counts())
    print(f"Saved to: {output_path}\n")

    return df


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    train_df = process_split("train.txt", "train_processed.csv")
    test_df = process_split("test.txt", "test_processed.csv")
    val_df = process_split("val.txt", "val_processed.csv")

    combined_df = pd.concat([train_df, test_df, val_df], ignore_index=True)
    combined_df = combined_df.drop_duplicates()
    combined_path = os.path.join(PROCESSED_DIR, "combined_processed.csv")
    combined_df.to_csv(combined_path, index=False)

    print("Combined dataset shape:", combined_df.shape)
    if not combined_df.empty:
        print(combined_df["label"].value_counts())
    print(f"Saved combined dataset to: {combined_path}")


if __name__ == "__main__":
    main()