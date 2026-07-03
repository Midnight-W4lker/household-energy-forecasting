"""Parsing and strictly past-looking time-series feature engineering."""

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "Global_active_power"


def load_hourly(path: str | Path) -> pd.Series:
    raw = pd.read_csv(
        path,
        sep=";",
        na_values=["?", ""],
        usecols=["Date", "Time", TARGET],
        low_memory=False,
    )
    timestamp = pd.to_datetime(raw.pop("Date") + " " + raw.pop("Time"), format="%d/%m/%Y %H:%M:%S")
    values = pd.to_numeric(raw[TARGET], errors="coerce")
    minute = pd.Series(values.to_numpy(), index=timestamp, name=TARGET).sort_index()
    hourly = minute.resample("h").agg(lambda x: x.mean() if x.notna().sum() >= 45 else np.nan)
    return hourly.interpolate(limit=3, limit_direction="both")


def supervised_features(series: pd.Series) -> pd.DataFrame:
    frame = pd.DataFrame({"y": series.astype(float)})
    index = frame.index
    frame["hour_sin"] = np.sin(2 * np.pi * index.hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * index.hour / 24)
    frame["weekday_sin"] = np.sin(2 * np.pi * index.dayofweek / 7)
    frame["weekday_cos"] = np.cos(2 * np.pi * index.dayofweek / 7)
    frame["weekend"] = (index.dayofweek >= 5).astype(int)
    for lag in [1, 2, 3, 24, 48, 168]:
        frame[f"lag_{lag}"] = frame["y"].shift(lag)
    frame["rolling_mean_24"] = frame["y"].shift(1).rolling(24).mean()
    frame["rolling_std_24"] = frame["y"].shift(1).rolling(24).std()
    frame["rolling_mean_168"] = frame["y"].shift(1).rolling(168).mean()
    return frame.dropna()


def temporal_folds(length: int, horizon: int = 24, folds: int = 3):
    """Return expanding-window indices with identical, non-overlapping horizons."""
    if length <= horizon * (folds + 1):
        raise ValueError("Series is too short for requested temporal folds.")
    first_test = length - horizon * folds
    return [(np.arange(0, first_test + i * horizon), np.arange(first_test + i * horizon, first_test + (i + 1) * horizon)) for i in range(folds)]

