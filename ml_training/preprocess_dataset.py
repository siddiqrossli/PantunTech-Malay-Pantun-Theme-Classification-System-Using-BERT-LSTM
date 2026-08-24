"""Prepare the Malay pantun dataset for LSTM and BERT training."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "1.xlsx"
OUTPUT_PATH = BASE_DIR / "cleaned_pantun_dataset.csv"

OUTPUT_LABEL_COLUMN = "Tema Baharu"

NEW_DATASET_SHEET = "Dataset ROS (Disyorkan)"
NEW_PANTUN_COLUMNS = [
    "Baris 1 (Pembayang)",
    "Baris 2 (Pembayang)",
    "Baris 3 (Maksud)",
    "Baris 4 (Maksud)",
]
NEW_LABEL_COLUMN = "Tema (6 Kelas)"
NEW_REQUIRED_COLUMNS = [
    "No. Baru",
    "ID Asal",
    *NEW_PANTUN_COLUMNS,
    NEW_LABEL_COLUMN,
    "Sumber",
    "Pengarang",
    "Jenis Data",
]


def clean_text(value: str) -> str:
    """Normalize text while preserving Malay letters and word boundaries."""
    text = str(value).lower()
    text = re.sub(r"[^a-zA-ZÀ-ÿ\u0100-\u017F\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def validate_columns(df: pd.DataFrame, required_columns: list[str]) -> None:
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"Missing required dataset columns: {missing}")


def read_new_dataset() -> pd.DataFrame:
    preview = pd.read_excel(
        DATASET_PATH,
        sheet_name=NEW_DATASET_SHEET,
        header=None,
        nrows=20,
    )
    header_rows = preview.index[
        preview.apply(
            lambda row: set(NEW_REQUIRED_COLUMNS).issubset(set(row.dropna())),
            axis=1,
        )
    ].tolist()
    if not header_rows:
        raise ValueError("Unable to locate the new dataset header row.")

    df = pd.read_excel(
        DATASET_PATH,
        sheet_name=NEW_DATASET_SHEET,
        header=header_rows[0],
    )
    validate_columns(df, NEW_REQUIRED_COLUMNS)
    return df


def prepare_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset file not found: {DATASET_PATH}")

    df = read_new_dataset()

    total_rows = len(df)
    ros_rows = int(df["Jenis Data"].astype(str).str.contains("ROS", na=False).sum())
    original_rows = int(df["Jenis Data"].astype(str).str.strip().eq("Asal").sum())
    df = df.dropna(subset=[*NEW_PANTUN_COLUMNS, NEW_LABEL_COLUMN]).copy()

    for column in NEW_PANTUN_COLUMNS:
        df[column] = df[column].astype(str).str.strip()

    df[OUTPUT_LABEL_COLUMN] = df[NEW_LABEL_COLUMN].astype(str).str.strip()
    full_text = df[NEW_PANTUN_COLUMNS].agg(" ".join, axis=1).map(clean_text)
    meaning_text = df[NEW_PANTUN_COLUMNS[2:]].agg(" ".join, axis=1).map(clean_text)
    df["pantun_text"] = meaning_text + " " + full_text
    df = df[df["pantun_text"].str.len() > 0].copy()
    df = df[df[OUTPUT_LABEL_COLUMN].str.len() > 0].copy()

    output_columns = [
        "No. Baru",
        "ID Asal",
        *NEW_PANTUN_COLUMNS,
        NEW_LABEL_COLUMN,
        OUTPUT_LABEL_COLUMN,
        "Sumber",
        "Pengarang",
        "Jenis Data",
        "pantun_text",
    ]
    cleaned_df = df[output_columns]
    cleaned_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    theme_counts = cleaned_df[OUTPUT_LABEL_COLUMN].value_counts().sort_index()
    print("Dataset preparation complete")
    print(f"Source file: {DATASET_PATH}")
    print(f"Total workbook rows: {total_rows}")
    print(f"Original rows included: {original_rows}")
    print(f"ROS duplicate rows included: {ros_rows}")
    print(f"Rows after cleaning: {len(cleaned_df)}")
    print(f"Total theme classes: {cleaned_df[OUTPUT_LABEL_COLUMN].nunique()}")
    print("Records per theme:")
    for theme, count in theme_counts.items():
        print(f"- {theme}: {count}")
    print(f"Saved cleaned dataset: {OUTPUT_PATH}")

    return cleaned_df


def main() -> None:
    prepare_dataset()


if __name__ == "__main__":
    main()
