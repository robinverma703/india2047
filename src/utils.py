"""
utils.py
--------
Shared constants and helper functions used across the India@2047 project:
- Indicator definitions (name, description, default value, weight used for
  synthetic data generation)
- Scenario growth-rate definitions (Conservative / Balanced / Accelerated)
- Timeline years used throughout the dashboard
- Small helper functions used by preprocessing, training and prediction code

Keeping these in one place avoids "magic numbers" scattered across files and
makes the whole project easier to reason about / extend.
"""

from __future__ import annotations
from typing import Dict, List

# ---------------------------------------------------------------------------
# Development indicators
# ---------------------------------------------------------------------------
# `weight` is ONLY used to generate a realistic *synthetic* training dataset
# (see src/train_model.py -> generate_synthetic_dataset). It represents an
# assumed relative contribution of each indicator to an overall development
# score for the purpose of this experimental simulation. It is NOT an
# official or research-backed weighting.
INDICATORS: Dict[str, Dict] = {
    "education": {
        "label": "Education",
        "description": "Adult literacy rate. Real 2026 value: ~80.3% (World Bank / TheGlobalEconomy, WDI series).",
        "default": 80,
        "weight": 0.17,
    },
    "digital_literacy": {
        "label": "Digital Literacy",
        "description": "Derived proxy (avg of literacy & internet access) — no single official Indian digital-literacy index exists at this granularity.",
        "default": 76,
        "weight": 0.12,
    },
    "employment": {
        "label": "Employment",
        "description": "Employment rate (Worker Population Ratio). Real 2026 value: ~53.1% (PLFS, MoSPI).",
        "default": 53,
        "weight": 0.15,
    },
    "digital_access": {
        "label": "Internet / Digital Access",
        "description": "Individuals using the internet (% of population). Real 2025-26 value: ~70-71.5% (World Bank / ITU).",
        "default": 71,
        "weight": 0.13,
    },
    "renewable_energy": {
        "label": "Renewable Energy",
        "description": "Non-fossil installed electricity capacity share. Real 2022 anchor: 42.3% (Ministry of New & Renewable Energy), trending toward the 2030 target of 50%.",
        "default": 50,
        "weight": 0.10,
    },
    "startup_activity": {
        "label": "Startup / Economic Activity",
        "description": "DPIIT-recognised startups, normalized. Real 2026 value: 240,106 startups (Startup India / DPIIT).",
        "default": 96,
        "weight": 0.13,
    },
    "healthcare": {
        "label": "Healthcare",
        "description": "UHC (Universal Health Coverage) service coverage index, 0-100 scale. Real ~2021-24 value: ~64-67 (WHO / World Bank).",
        "default": 69,
        "weight": 0.12,
    },
    "infrastructure": {
        "label": "Infrastructure",
        "description": "Access to electricity (% of population). Real 2026 value: ~99.9% (World Bank SDG7 Tracking, post-Saubhagya scheme).",
        "default": 99,
        "weight": 0.08,
    },
}

FEATURE_ORDER: List[str] = list(INDICATORS.keys())

# ---------------------------------------------------------------------------
# Timeline used across the app
# ---------------------------------------------------------------------------
TIMELINE_YEARS: List[int] = [2026, 2030, 2035, 2040, 2045, 2047]

# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
# `annual_growth` is an approximate compound annual improvement rate (in
# index points terms, applied multiplicatively with diminishing returns as
# an indicator approaches 100) used purely to *simulate* a plausible future
# trajectory for the chosen scenario. These are illustrative assumptions,
# not economic forecasts.
SCENARIOS: Dict[str, Dict] = {
    "Conservative": {
        "annual_growth": 0.006,
        "description": "Slow, steady improvement with limited policy acceleration.",
        "color": "#8B95A5",
    },
    "Balanced": {
        "annual_growth": 0.014,
        "description": "Moderate, sustained improvement across most indicators.",
        "color": "#1E88E5",
    },
    "Accelerated": {
        "annual_growth": 0.024,
        "description": "Strong reform-driven improvement across all indicators.",
        "color": "#FF6D00",
    },
}


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    """Clamp a numeric value into [low, high]."""
    return max(low, min(high, value))


def project_indicator(current_value: float, years_ahead: int, annual_growth: float) -> float:
    """
    Project a single indicator forward using a diminishing-returns growth
    model: the closer the indicator is to 100, the harder it becomes to
    improve further (mirrors real-world development economics where the
    "last mile" is the hardest).
    """
    value = current_value
    for _ in range(years_ahead):
        headroom = (100.0 - value) / 100.0  # shrinks as value -> 100
        value = value + (annual_growth * 100.0) * headroom
    return clamp(value)


def get_feature_vector(indicator_values: Dict[str, float]) -> List[float]:
    """Return indicator values in the fixed FEATURE_ORDER used by the model."""
    return [float(indicator_values[key]) for key in FEATURE_ORDER]
