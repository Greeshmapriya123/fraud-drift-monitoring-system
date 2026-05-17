"""
data_loader.py
--------------
Loads the credit card fraud dataset and provides train/test
and reference/current window splits.
"""

import os

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH  = os.path.join("data", "creditcard.csv")
TARGET_COL = "Class"
DROP_COLS  = ["Time"]


def load_raw_data(path: str = DATA_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Download creditcard.csv from Kaggle and place it in data/."
        )
    df = pd.read_csv(path)
    print(f"[data_loader] Loaded {len(df):,} rows from '{path}'.")
    return df


def get_features_and_target(df: pd.DataFrame):
    drop = [TARGET_COL] + [c for c in DROP_COLS if c in df.columns]
    return df.drop(columns=drop), df[TARGET_COL]


def split_train_test(X: pd.DataFrame, y: pd.Series,
                     test_size: float = 0.2, random_state: int = 42):
    return train_test_split(X, y, test_size=test_size,
                            stratify=y, random_state=random_state)


def get_reference_current_split(df: pd.DataFrame, reference_frac: float = 0.7):
    """
    Chronological split: first 70% = reference window (training period),
    last 30% = current window (recent production traffic).
    """
    split_idx = int(len(df) * reference_frac)
    reference = df.iloc[:split_idx].copy()
    current   = df.iloc[split_idx:].copy()
    print(
        f"[data_loader] Reference: {len(reference):,} rows | "
        f"Current: {len(current):,} rows"
    )
    return reference, current
