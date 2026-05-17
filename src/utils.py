"""
utils.py
--------
Shared helpers for file I/O across the pipeline and dashboard.
"""

import json
import os

import pandas as pd


def ensure_dirs(*dirs: str) -> None:
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def save_csv(df: pd.DataFrame, path: str) -> None:
    ensure_dirs(os.path.dirname(path))
    df.to_csv(path, index=False)
    print(f"[utils] Saved -> {path}")


def save_json(data: dict, path: str) -> None:
    ensure_dirs(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[utils] Saved -> {path}")


def load_csv_safe(path: str, label: str = "file") -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{label} not found at '{path}'.\n\n"
            "Run the pipeline first:\n"
            "  python -m src.model_training\n"
            "  python -m src.drift_detection"
        )
    return pd.read_csv(path)


def load_json_safe(path: str, label: str = "file") -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{label} not found at '{path}'.\n\n"
            "Run the pipeline first:\n"
            "  python -m src.model_training\n"
            "  python -m src.drift_detection"
        )
    with open(path) as f:
        return json.load(f)
