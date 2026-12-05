from __future__ import annotations

import numpy as np
import pandas as pd


def make_dataset(panels: dict[str, pd.DataFrame], future: pd.DataFrame,
                 dates: pd.DatetimeIndex | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Build pooled cross-sectional samples without filling missing values with zeros."""
    index = future.index if dates is None else pd.DatetimeIndex(dates)
    standardized = {}
    for name, panel in panels.items():
        frame = panel.reindex(index).astype(float).replace([np.inf, -np.inf], np.nan)
        mean = frame.mean(axis=1)
        std = frame.std(axis=1).replace(0, np.nan)
        standardized[name] = frame.sub(mean, axis=0).div(std, axis=0)
    if not standardized:
        return pd.DataFrame(), pd.Series(dtype=float)
    x = pd.concat({name: frame.stack(future_stack=True) for name, frame in standardized.items()}, axis=1)
    y = future.reindex(index).stack(future_stack=True).rename("target")
    joined = x.join(y, how="inner")
    joined = joined.replace([np.inf, -np.inf], np.nan)
    joined = joined.dropna(subset=["target"]).dropna()
    return joined.drop(columns=["target"]), joined["target"]


def fit_linear_ridge(x_train: pd.DataFrame, y_train: pd.Series, alpha: float = 1.0):
    """A deterministic fallback model; x must already be free of missing values."""
    from sklearn.linear_model import Ridge

    model = Ridge(alpha=alpha)
    model.fit(x_train, y_train)
    return model


def fit_xgboost(x_train: pd.DataFrame, y_train: pd.Series):
    from xgboost import XGBRegressor

    model = XGBRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        missing=np.nan, random_state=42, n_jobs=2,
    )
    # XGBoost handles NaN internally; callers may pass the dataset before dropna if desired.
    model.fit(x_train, y_train)
    return model
