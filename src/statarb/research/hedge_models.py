"""Causal hedge-ratio models: static OLS, rolling OLS and a Kalman filter.

Each returns a DataFrame (alpha, hedge_ratio, spread) indexed like the input.
Out-of-sample values at date t use parameters estimated before t.
"""

import numpy as np
import pandas as pd
from statsmodels.regression.rolling import RollingOLS
from statsmodels.tools import add_constant

from src.statarb.research.hedge_ratio import estimate_hedge_ratio


def _frame(a, b, alpha, beta) -> pd.DataFrame:
    return pd.DataFrame(
        {"alpha": alpha, "hedge_ratio": beta, "spread": a - alpha - beta * b},
        index=a.index,
    )


def static_ols(a: pd.Series, b: pd.Series, train_size: int) -> pd.DataFrame:
    fit = estimate_hedge_ratio(a.iloc[:train_size], b.iloc[:train_size])
    alpha = pd.Series(fit["alpha"], index=a.index)
    beta = pd.Series(fit["hedge_ratio"], index=a.index)
    return _frame(a, b, alpha, beta)


def rolling_ols(a: pd.Series, b: pd.Series, train_size: int,
                window: int = 60) -> pd.DataFrame:
    if not 30 <= window <= train_size:
        raise ValueError("window must be between 30 and train_size.")
    params = RollingOLS(a, add_constant(b.rename("B")), window=window).fit(
        params_only=True
    ).params.shift(1)  # use only data up to t-1
    return _frame(a, b, params["const"], params["B"])


def kalman_filter(a: pd.Series, b: pd.Series, train_size: int,
                  delta: float = 1e-5) -> pd.DataFrame:
    """State [alpha, beta] follows a random walk; A_t = alpha + beta*B_t + noise."""
    if not 0 < delta < 1:
        raise ValueError("delta must be between 0 and 1.")
    fit = estimate_hedge_ratio(a.iloc[:train_size], b.iloc[:train_size])
    state = np.array([fit["alpha"], fit["hedge_ratio"]])
    residuals = a.iloc[:train_size] - state[0] - state[1] * b.iloc[:train_size]
    obs_var = max(float(residuals.var()), 1e-8)
    state_cov = np.eye(2) * 1e-2
    noise = np.eye(2) * delta / (1 - delta)

    alphas, betas = np.empty(len(a)), np.empty(len(a))
    for i, (y, x) in enumerate(zip(a.to_numpy(), b.to_numpy())):
        state_cov = state_cov + noise
        alphas[i], betas[i] = state  # prediction, before seeing y
        h = np.array([1.0, x])
        gain = state_cov @ h / (h @ state_cov @ h + obs_var)
        state = state + gain * (y - h @ state)
        state_cov = state_cov - np.outer(gain, h) @ state_cov

    return _frame(a, b, pd.Series(alphas, a.index), pd.Series(betas, a.index))


MODELS = {"ols": static_ols, "rolling": rolling_ols, "kalman": kalman_filter}
