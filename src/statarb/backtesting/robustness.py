"""Parameter-grid and volatility-regime analysis of out-of-sample results."""

from itertools import product

import numpy as np
import pandas as pd

from src.statarb.backtesting.walk_forward import walk_forward


def parameter_grid(prices, selections, model: str,
                   entries=(1.5, 2.0, 2.5), windows=(20, 40),
                   costs=(0.0005, 0.001, 0.002), **kwargs) -> pd.DataFrame:
    rows = []
    for entry, window, cost in product(entries, windows, costs):
        result = walk_forward(prices, selections, model, entry=entry,
                              window=window, transaction_cost=cost, **kwargs)
        rows.append({"model": model, "entry": entry, "window": window,
                     "cost": cost, "total_return": result["total_return"],
                     "trades": len(result["trades"]),
                     **result["performance_metrics"]})
    return pd.DataFrame(rows)


def regime_report(equity_curve: pd.DataFrame, prices: pd.DataFrame,
                  window: int = 20) -> pd.DataFrame:
    """Split daily returns by high/low trailing market volatility.

    The market is the equal-weight universe. The median cut-off uses the whole
    test period, so this describes results and is not a trading signal.
    """
    market = prices.pct_change(fill_method=None).mean(axis=1)
    vol = market.rolling(window).std().shift(1).reindex(equity_curve.index)
    valid = vol.notna()
    labels = np.where(vol[valid] > vol[valid].median(), "high_vol", "low_vol")
    grouped = equity_curve.loc[valid, "daily_return"].groupby(labels)
    report = grouped.agg(["count", "mean", "std"])
    report["sharpe"] = report["mean"] / report["std"].replace(0, np.nan) * np.sqrt(252)
    return report
