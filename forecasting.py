"""
forecasting.py
==============
The honest modelling task for AeroSense, plus the leakage audit that
explains why the original Lab 14 scores were not meaningful.

Why this module exists
----------------------
In the first version of this project the classifiers predicted *today's*
AQI category from features that included *today's* PM2.5. But the AQI (and
therefore its category) is calculated directly from PM2.5 (US-EPA
breakpoints in data_loader._pm25_to_aqi). A decision tree only has to
learn the breakpoints, so 99% accuracy says nothing about air quality -
it is target leakage.

The fixed task is a real forecasting problem:

    Given today's readings for a city, predict TOMORROW's AQI category
    (classification) and TOMORROW's PM2.5 (regression).

and it is evaluated the way a forecaster would be:

* chronological split - train on earlier dates, test on later dates
  (a random split lets the model peek at neighbouring days);
* the scaler lives inside a Pipeline, so it is fitted on training rows only;
* every model is compared with two baselines: "always predict the most
  common class" and "persistence" (tomorrow = today). A model that cannot
  beat persistence has learned nothing useful.

Author: Team AeroSense (Haris 24F-AI-130, Sapna 24F-AI-150, Nimoon 24F-AI-145)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data_loader import _aqi_to_category, _pm25_to_aqi
from preprocessor import CATEGORY_TO_LABEL

CITIES = ["Faisalabad", "Islamabad", "Karachi", "Lahore", "Peshawar"]

# Inputs available on day t. Nothing from day t+1 is allowed in here.
FORECAST_FEATURES = [
    "temperature",
    "humidity",
    "wind_speed",
    "pm25",
    "pm10",
    "no2",
    "doy_sin",
    "doy_cos",
] + [f"city_{c}" for c in CITIES]

CLASS_TARGET = "next_category_label"
REG_TARGET = "next_pm25"


# ---------------------------------------------------------------------------
# Building the forecasting table
# ---------------------------------------------------------------------------
def build_forecast_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the daily table into (today's features -> tomorrow's targets).

    Rows are paired within each city only, and only when the next row is
    exactly one calendar day later (gaps never create a false pair).

    Args:
        df: Cleaned dataset with city, date, pollutant and weather columns.

    Returns:
        A new DataFrame with FORECAST_FEATURES, the two targets and date.
    """
    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values(["city", "date"]).reset_index(drop=True)

    grouped = frame.groupby("city", sort=False)
    next_date = grouped["date"].shift(-1)
    frame[REG_TARGET] = grouped["pm25"].shift(-1)
    frame["next_category"] = grouped["aqi_category"].shift(-1)

    consecutive = (next_date - frame["date"]) == pd.Timedelta(days=1)
    frame = frame[consecutive].copy()

    day_of_year = frame["date"].dt.dayofyear
    frame["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.0)
    frame["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.0)
    for city in CITIES:
        frame[f"city_{city}"] = (frame["city"] == city).astype(int)

    frame[CLASS_TARGET] = frame["next_category"].map(CATEGORY_TO_LABEL)
    frame["today_label"] = frame["aqi_category"].map(CATEGORY_TO_LABEL)
    return frame.reset_index(drop=True)


def chronological_split(frame: pd.DataFrame, test_fraction: float = 0.2):
    """Split by date: every test row is later than every training row.

    Args:
        frame: Output of build_forecast_frame().
        test_fraction: Share of distinct dates held out at the end.

    Returns:
        tuple: (train_frame, test_frame, cutoff_date)
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    dates = np.sort(frame["date"].unique())
    cutoff = dates[int(len(dates) * (1 - test_fraction))]
    # Sorted by date so any "last N% of training rows" validation split
    # (e.g. Keras validation_split) is also the most recent period.
    train = frame[frame["date"] < cutoff].sort_values(["date", "city"])
    test = frame[frame["date"] >= cutoff].sort_values(["date", "city"])
    return train, test, pd.Timestamp(cutoff)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ClassScore:
    name: str
    accuracy: float
    balanced_accuracy: float
    macro_f1: float


def _score(name, y_true, y_pred) -> ClassScore:
    return ClassScore(
        name=name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    )


def evaluate_forecast_classifiers(frame: pd.DataFrame, test_fraction: float = 0.2):
    """Train and score tomorrow's-category classifiers against baselines.

    Returns:
        dict with "scores" (list[ClassScore]), "models", "y_test",
        "predictions" (name -> array) and "cutoff".
    """
    train, test, cutoff = chronological_split(frame, test_fraction)
    X_tr, y_tr = train[FORECAST_FEATURES], train[CLASS_TARGET]
    X_te, y_te = test[FORECAST_FEATURES], test[CLASS_TARGET]

    majority = int(y_tr.mode().iloc[0])
    preds = {
        "Majority class": np.full(len(y_te), majority),
        "Persistence (tomorrow = today)": test["today_label"].to_numpy(),
    }
    models = {
        "KNN (k=15)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
        "Decision Tree (depth 4)": make_pipeline(
            StandardScaler(), DecisionTreeClassifier(max_depth=4, random_state=42)
        ),
    }
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        preds[name] = model.predict(X_te)

    scores = [_score(name, y_te, p) for name, p in preds.items()]
    return {
        "scores": scores,
        "models": models,
        "y_test": y_te.to_numpy(),
        "predictions": preds,
        "cutoff": cutoff,
    }


def persistence_pm25_mae(frame: pd.DataFrame, test_fraction: float = 0.2) -> float:
    """MAE of the 'tomorrow's PM2.5 = today's PM2.5' baseline on the test dates."""
    _, test, _ = chronological_split(frame, test_fraction)
    return float(mean_absolute_error(test[REG_TARGET], test["pm25"]))


def regression_split(frame: pd.DataFrame, test_fraction: float = 0.2):
    """Chronological X/y split for the next-day PM2.5 regression."""
    train, test, _ = chronological_split(frame, test_fraction)
    return (train[FORECAST_FEATURES], train[REG_TARGET], test[FORECAST_FEATURES], test[REG_TARGET])


def category_from_pm25(pm25: float) -> str:
    """PM2.5 -> AQI -> category, using the same rules as the dataset."""
    return _aqi_to_category(_pm25_to_aqi(pm25))


# ---------------------------------------------------------------------------
# Leakage audit
# ---------------------------------------------------------------------------
def leakage_audit(df: pd.DataFrame) -> list[tuple[str, float, float]]:
    """Reproduce the original (leaky) setup next to leakage-free variants.

    Returns:
        list of (description, accuracy, balanced_accuracy). Balanced accuracy
        averages recall per class, so "always say Unhealthy" scores ~0.33
        instead of looking excellent.
    """
    labelled = df.copy()
    labelled["category_label"] = labelled["aqi_category"].map(CATEGORY_TO_LABEL)

    def tree():
        return make_pipeline(StandardScaler(), DecisionTreeClassifier(max_depth=6, random_state=42))

    def same_day(features):
        X, y = labelled[features], labelled["category_label"]
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        pred = tree().fit(X_tr, y_tr).predict(X_te)
        return float(accuracy_score(y_te, pred)), float(balanced_accuracy_score(y_te, pred))

    weather = ["temperature", "humidity", "wind_speed"]
    rows = [
        (
            "Original: today's category, PM2.5 in the inputs, random split",
            *same_day(weather + ["pm25", "pm10", "no2"]),
        ),
        ("Today's category, PM2.5 and PM10 removed, random split", *same_day(weather + ["no2"])),
    ]
    result = evaluate_forecast_classifiers(build_forecast_frame(df))
    for s in result["scores"]:
        rows.append(
            (f"Fixed: tomorrow's category, chronological split - {s.name}", s.accuracy, s.balanced_accuracy)
        )
    return rows
