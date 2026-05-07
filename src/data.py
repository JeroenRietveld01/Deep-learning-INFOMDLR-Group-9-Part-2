from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import scipy.io as sio


class MinMaxScaler11:
    """Min-max scaler that maps data into [-1, 1]."""

    def __init__(self) -> None:
        self.data_min_: float | None = None
        self.data_max_: float | None = None
        self.fitted: bool = False

    def fit(self, x: np.ndarray) -> "MinMaxScaler11":
        x = np.asarray(x, dtype=np.float32).reshape(-1, 1)
        self.data_min_ = float(np.min(x))
        self.data_max_ = float(np.max(x))
        self.fitted = True
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if not self.fitted or self.data_min_ is None or self.data_max_ is None:
            raise RuntimeError("Scaler must be fitted before transform.")
        x = np.asarray(x, dtype=np.float32).reshape(-1, 1)
        denom = max(self.data_max_ - self.data_min_, 1e-8)
        x01 = (x - self.data_min_) / denom
        return (x01 * 2.0 - 1.0).astype(np.float32)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        if not self.fitted or self.data_min_ is None or self.data_max_ is None:
            raise RuntimeError("Scaler must be fitted before inverse_transform.")
        x = np.asarray(x, dtype=np.float32).reshape(-1, 1)
        x01 = (x + 1.0) / 2.0
        return (x01 * (self.data_max_ - self.data_min_) + self.data_min_).astype(np.float32)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


@dataclass
class SplitData:
    train: np.ndarray
    holdout: np.ndarray


def load_mat_series(path: str | Path, key: str = "Xtrain") -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"MAT file not found: {path}")
    data = sio.loadmat(path.as_posix())
    if key not in data:
        keys = [k for k in data.keys() if not k.startswith("__")]
        raise KeyError(f"Key '{key}' not found in {path}. Available: {keys}")
    arr = np.asarray(data[key]).reshape(-1).astype(np.float32)
    return arr


def load_xtrain(path: str | Path = "Xtrain.mat") -> np.ndarray:
    return load_mat_series(path, key="Xtrain")


def recursive_holdout_split(series: np.ndarray, holdout_size: int = 200) -> SplitData:
    series = np.asarray(series, dtype=np.float32).reshape(-1)
    if len(series) <= holdout_size:
        raise ValueError("Series length must be larger than holdout size.")
    return SplitData(train=series[:-holdout_size], holdout=series[-holdout_size:])


def make_windows(series: np.ndarray, lookback: int, horizon: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    series = np.asarray(series, dtype=np.float32).reshape(-1)
    n = len(series) - lookback - horizon + 1
    if n <= 0:
        raise ValueError("Series is too short for selected lookback/horizon.")

    x = np.zeros((n, lookback), dtype=np.float32)
    y = np.zeros((n, horizon), dtype=np.float32)
    for i in range(n):
        x[i] = series[i : i + lookback]
        y[i] = series[i + lookback : i + lookback + horizon]
    return x, y


def save_scaler(scaler: MinMaxScaler11, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)


def load_scaler(path: str | Path) -> MinMaxScaler11:
    return joblib.load(Path(path))
