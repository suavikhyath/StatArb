"""Ornstein-Uhlenbeck fit via its exact AR(1) discretisation."""

import numpy as np
import pandas as pd


def fit_ou(spread: pd.Series, dt: float = 1.0) -> dict | None:
    """Fit dX = theta*(mu - X)dt + sigma*dW. None if not mean-reverting."""
    x = spread.dropna().to_numpy(dtype=float)
    if len(x) < 30 or dt <= 0 or np.ptp(x) == 0:
        raise ValueError("Need 30+ non-constant observations and positive dt.")

    slope, intercept = np.polyfit(x[:-1], x[1:], 1)
    if not 0 < slope < 1:
        return None

    residual_var = np.var(x[1:] - intercept - slope * x[:-1], ddof=2)
    theta = -np.log(slope) / dt
    return {
        "theta": float(theta),
        "mu": float(intercept / (1 - slope)),
        "sigma": float(np.sqrt(residual_var * 2 * theta / (1 - slope**2))),
        "half_life": float(np.log(2) / theta),
    }
