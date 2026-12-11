import numpy as np
import pandas as pd
import pytest

from src.statarb.backtesting.walk_forward import (
    make_folds, select_by_fold, walk_forward)
from src.statarb.research.hedge_models import MODELS
from src.statarb.research.ou import fit_ou


def synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    b = 100 + np.cumsum(rng.normal(0, 1, n))
    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = 0.9 * spread[i - 1] + rng.normal(0, 1)
    return pd.DataFrame({"A": 10 + 1.5 * b + spread, "B": b},
                        index=pd.bdate_range("2020-01-01", periods=n))


@pytest.mark.parametrize("model", MODELS)
def test_models_do_not_look_ahead(model):
    prices = synthetic()
    changed = prices.copy()
    changed.iloc[400:] *= 1.3
    first = MODELS[model](prices.A, prices.B, 252)
    second = MODELS[model](changed.A, changed.B, 252)
    pd.testing.assert_frame_equal(first.iloc[:400], second.iloc[:400])


def test_ou_recovers_half_life():
    prices = synthetic(20000)
    spread = prices.A - 10 - 1.5 * prices.B
    assert fit_ou(spread)["half_life"] == pytest.approx(np.log(2) / -np.log(0.9), rel=0.15)


def test_folds_are_contiguous():
    folds = make_folds(600, 252, 126)
    assert all(a[2] == b[1] for a, b in zip(folds, folds[1:]))
    assert folds[-1][2] == 600


@pytest.mark.parametrize("model", MODELS)
def test_walk_forward_end_to_end(model):
    prices = synthetic()
    selections = select_by_fold(prices, 252, 126, min_correlation=0.5)
    assert any(pairs for _, pairs in selections)
    result = walk_forward(prices, selections, model, entry=1.0)
    assert len(result["equity_curve"]) == 600 - 252
    assert len(result["trades"]) > 0
    assert result["equity_curve"]["gross_exposure"].iloc[-1] == 0
