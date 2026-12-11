"""Walk-forward evaluation: select on train, trade on the following test block."""

import pandas as pd

from src.statarb.backtesting.engine import run_backtest
from src.statarb.research.hedge_models import MODELS
from src.statarb.research.screening import screen_pairs
from src.statarb.research.zscore import calculate_zscore
from src.statarb.strategy.position_sizing import calculate_position_size
from src.statarb.strategy.signals import generate_positions


def make_folds(n: int, train_size: int, test_size: int) -> list:
    """(train_start, test_start, test_end) positions, test_end exclusive."""
    if train_size < 60 or test_size < 5:
        raise ValueError("train_size must be >= 60 and test_size >= 5.")
    folds = [(s - train_size, s, min(s + test_size, n))
             for s in range(train_size, n, test_size) if n - s >= 5]
    if not folds:
        raise ValueError("Not enough data for one fold.")
    return folds


def select_by_fold(prices: pd.DataFrame, train_size: int, test_size: int,
                   **screen_kwargs) -> list:
    return [
        (fold, screen_pairs(prices.iloc[fold[0]:fold[1]], **screen_kwargs))
        for fold in make_folds(len(prices), train_size, test_size)
    ]


def walk_forward(prices: pd.DataFrame, selections: list, model: str = "ols",
                 entry: float = 2.0, exit_: float = 0.0, window: int = 20,
                 capital: float = 100_000, max_pairs: int = 10,
                 transaction_cost: float = 0.001, slippage: float = 0.0005) -> dict:
    """Run one stitched out-of-sample backtest.

    Share counts are fixed at entry and sized off initial capital (no
    compounding). Positions are flattened at the end of every fold.
    """
    targets = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)

    for (start, test_start, end), pairs in selections:
        block = prices.iloc[start:end]
        train_size = test_start - start
        # Last signal day that still executes inside the data.
        flat_from = end - 1 if end < len(prices) else end - 2

        for pair in pairs:
            a, b = block[pair["a"]], block[pair["b"]]
            params = MODELS[model](a, b, train_size)
            z = calculate_zscore(params["spread"].dropna(), window)
            z = z.reindex(block.index).iloc[train_size:]
            position = generate_positions(z, entry, exit_)

            held, shares_a, shares_b = 0, 0.0, 0.0
            for i, (date, signal) in enumerate(position.items(), test_start):
                beta = params.at[date, "hedge_ratio"]
                if i >= flat_from or beta <= 0:
                    signal = 0
                if signal != held:
                    size = calculate_position_size(
                        int(signal), a[date], b[date], beta,
                        capital, allocation=1 / max_pairs,
                    )
                    held = signal
                    shares_a, shares_b = size["shares_a"], size["shares_b"]
                targets.at[date, pair["a"]] += shares_a
                targets.at[date, pair["b"]] += shares_b

    first = selections[0][0][1]
    return run_backtest(prices.iloc[first:], targets.iloc[first:], capital,
                        transaction_cost, slippage)
