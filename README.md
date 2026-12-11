# StatArb: Pairs-Trading Research Framework

A walk-forward study of pairs trading on S&P 500 equities, comparing three
hedge-ratio estimators: static OLS, rolling OLS and a Kalman filter.

## Results

Data from 2018–2025. The first 504 trading days are used only for training.

| Model | Total return | CAGR | Sharpe | Max drawdown | Trades |
|---|---|---|---|---|---|
| Static OLS | -2.59% | -0.44% | -0.61 | -3.80% | 80 |
| Rolling OLS | -2.01% | -0.34% | -0.48 | -3.27% | 88 |
| Kalman filter | -3.09% | -0.52% | -0.74 | -4.52% | 116 |

**None of the three was profitable after costs** in the baseline setting.
"Trades" counts individual stock orders, not round-trip pair trades.

## Method

Each walk-forward fold trains on 504 days and trades the next 126.

1. **Screening (training data only):** same GICS sector, return correlation of
   at least 0.7, Engle-Granger cointegration test, Benjamini-Hochberg
   correction (FDR 0.05), positive hedge ratio and an Ornstein-Uhlenbeck
   half-life of 2–60 days. At most 10 pairs are kept.
2. **Signals:** enter at a z-score of ±2.0 and exit at 0, using a 20-day window.
   The rolling OLS window is 60 days.
3. **Execution:** one-day delay, 0.1% transaction cost, 0.05% slippage and 3%
   annual borrow fee.

## Run

    pip install -r requirements.txt
    pytest
    python run_research.py

Outputs are written to `results/`, including selected pairs, trades, equity
curves, a parameter grid and a high/low volatility split.

## Limitations

- Uses current index members with complete price histories (survivorship bias).
- Position sizes do not compound, and positions close at each fold boundary.
- Assumes unlimited borrow availability and fills at the daily close.
- The parameter grid is a sensitivity check, not a way to pick the best setting.