"""Pair screening on a training window only."""

import pandas as pd

from src.statarb.research.cointegration import check_cointegration
from src.statarb.research.correlation import calculate_correlation
from src.statarb.research.hedge_ratio import estimate_hedge_ratio
from src.statarb.research.multiple_testing import adjust_pvalues
from src.statarb.research.ou import fit_ou
from src.statarb.research.pair_selection import rank_pairs
from src.statarb.research.returns import calculate_returns
from src.statarb.research.spread import calculate_spread


def screen_pairs(train: pd.DataFrame, sectors: dict | None = None,
                 min_correlation: float = 0.7, fdr: float = 0.05,
                 half_life_range: tuple = (2, 60), max_pairs: int = 10) -> list:
    """Correlation -> Engle-Granger -> Benjamini-Hochberg -> OU half-life."""
    correlation = calculate_correlation(calculate_returns(train))
    candidates = rank_pairs(correlation, min_correlation)
    rows = []
    for row in candidates.itertuples():
        a, b = row.ticker_a, row.ticker_b
        if row.correlation <= 0:
            continue
        if sectors and sectors.get(a) != sectors.get(b):
            continue
        p_value = check_cointegration(train[a], train[b])["p_value"]
        rows.append((a, b, p_value))
    if not rows:
        return []

    table = pd.DataFrame(rows, columns=["a", "b", "p"])
    table["q"] = adjust_pvalues(table["p"])

    selected = []
    for row in table[table["q"] < fdr].sort_values("q").itertuples():
        fit = estimate_hedge_ratio(train[row.a], train[row.b])
        if fit["hedge_ratio"] <= 0:
            continue
        spread = calculate_spread(train[row.a], train[row.b],
                                  fit["alpha"], fit["hedge_ratio"])
        ou = fit_ou(spread)
        if ou and half_life_range[0] <= ou["half_life"] <= half_life_range[1]:
            selected.append({"a": row.a, "b": row.b, "q_value": float(row.q),
                             "half_life": ou["half_life"]})
        if len(selected) == max_pairs:
            break
    return selected
