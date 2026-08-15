"""
preprocessing.py
-----------------
Data loading, cleaning and train/test splitting utilities for the
India@2047 development-score model.
"""

from __future__ import annotations
import os
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import FEATURE_ORDER

TARGET_COLUMN = "development_score"


def load_dataset(csv_path: str) -> pd.DataFrame:
    """
    Load the dataset CSV from disk. Raises a clear error if the file is
    missing so failures are easy to diagnose instead of a cryptic pandas
    traceback.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. "
            "Run 'python src/train_model.py' first — it auto-generates the "
            "synthetic dataset before training."
        )
    df = pd.read_csv(csv_path)
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning: drop exact duplicate rows, handle any missing values by
    imputing the column median (robust to outliers), and clip indicator /
    target columns into the valid [0, 100] range in case of any noise
    overshoot from synthetic generation.
    """
    df = df.copy()
    df = df.drop_duplicates()

    numeric_cols = FEATURE_ORDER + [TARGET_COLUMN]
    for col in numeric_cols:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].clip(lower=0, upper=100)

    return df


def split_features_target(df: pd.DataFrame):
    """Split a cleaned dataframe into feature matrix X and target vector y."""
    missing = [c for c in FEATURE_ORDER if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected feature columns: {missing}")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Dataset is missing target column: '{TARGET_COLUMN}'")

    X = df[FEATURE_ORDER]
    y = df[TARGET_COLUMN]
    return X, y


def train_test_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Convenience wrapper: clean -> split features/target -> train/test split."""
    df = clean_dataset(df)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test
