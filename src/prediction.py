"""
prediction.py
--------------
Loads the trained model + metadata and exposes helper functions used by the
Streamlit app to:
  - score the user's current indicator inputs
  - project indicators forward year-by-year for a chosen scenario
  - produce a full 2026 -> 2047 trajectory of development scores
  - compare all three scenarios at once
"""

from __future__ import annotations
import os
import json
from typing import Dict, List

import joblib
import pandas as pd

from src.utils import (
    FEATURE_ORDER,
    TIMELINE_YEARS,
    SCENARIOS,
    project_indicator,
    get_feature_vector,
)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(ROOT_DIR, "models", "model.pkl")
METRICS_PATH = os.path.join(ROOT_DIR, "models", "metrics.json")
IMPORTANCE_PATH = os.path.join(ROOT_DIR, "models", "feature_importance.json")
HISTORICAL_SCORE_PATH = os.path.join(ROOT_DIR, "data", "historical_development_score.csv")

BASE_YEAR = 2026


class ModelNotTrainedError(RuntimeError):
    pass


def _require_file(path: str, hint: str):
    if not os.path.exists(path):
        raise ModelNotTrainedError(
            f"Required file not found: {path}. {hint}"
        )


def load_model():
    _require_file(
        MODEL_PATH,
        "Run 'python src/train_model.py' first to train and save the model.",
    )
    return joblib.load(MODEL_PATH)


def load_metrics() -> dict:
    _require_file(METRICS_PATH, "Run 'python src/train_model.py' first.")
    with open(METRICS_PATH, "r") as f:
        return json.load(f)


def load_feature_importance() -> dict:
    _require_file(IMPORTANCE_PATH, "Run 'python src/train_model.py' first.")
    with open(IMPORTANCE_PATH, "r") as f:
        return json.load(f)


def load_historical_trajectory() -> pd.DataFrame:
    """
    Load India's REAL historical development-score trajectory (2015-2026),
    computed deterministically from real, sourced indicator values. See
    README.md "Dataset & Sources" for citations of every underlying figure.
    """
    _require_file(HISTORICAL_SCORE_PATH, "Run 'python src/train_model.py' first.")
    return pd.read_csv(HISTORICAL_SCORE_PATH)


def predict_score(model, indicator_values: Dict[str, float]) -> float:
    """Predict a development score (0-100) for a single set of indicator values."""
    vector = get_feature_vector(indicator_values)
    df_row = pd.DataFrame([vector], columns=FEATURE_ORDER)
    score = float(model.predict(df_row)[0])
    return max(0.0, min(100.0, score))


def project_indicators_for_year(
    indicator_values: Dict[str, float], year: int, annual_growth: float
) -> Dict[str, float]:
    """Project every indicator forward to a target year under a given scenario."""
    years_ahead = year - BASE_YEAR
    if years_ahead <= 0:
        return dict(indicator_values)
    return {
        key: project_indicator(value, years_ahead, annual_growth)
        for key, value in indicator_values.items()
    }


def simulate_trajectory(
    model, indicator_values: Dict[str, float], scenario_name: str
) -> pd.DataFrame:
    """
    Build the full development-score trajectory across TIMELINE_YEARS for a
    single scenario. Returns a DataFrame with columns: year, score.
    """
    scenario = SCENARIOS[scenario_name]
    annual_growth = scenario["annual_growth"]

    rows = []
    for year in TIMELINE_YEARS:
        projected_indicators = project_indicators_for_year(indicator_values, year, annual_growth)
        score = predict_score(model, projected_indicators)
        rows.append({"year": year, "score": round(score, 2)})

    return pd.DataFrame(rows)


def simulate_all_scenarios(
    model, indicator_values: Dict[str, float]
) -> Dict[str, pd.DataFrame]:
    """Return {scenario_name: trajectory_df} for every defined scenario."""
    return {
        name: simulate_trajectory(model, indicator_values, name)
        for name in SCENARIOS.keys()
    }


def summarize_simulation(
    model, indicator_values: Dict[str, float], scenario_name: str
) -> Dict:
    """
    High-level summary used by the dashboard's metric cards:
    current score, projected 2047 score, improvement %, and scenario label.
    """
    current_score = predict_score(model, indicator_values)
    trajectory = simulate_trajectory(model, indicator_values, scenario_name)
    projected_2047 = float(trajectory[trajectory["year"] == 2047]["score"].iloc[0])

    if current_score > 0:
        improvement_pct = ((projected_2047 - current_score) / current_score) * 100
    else:
        improvement_pct = 0.0

    return {
        "current_score": round(current_score, 2),
        "projected_2047": round(projected_2047, 2),
        "improvement_pct": round(improvement_pct, 2),
        "scenario": scenario_name,
        "trajectory": trajectory,
    }
