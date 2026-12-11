"""End-to-end research run. See README for usage."""

import argparse
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.statarb.backtesting.robustness import parameter_grid, regime_report
from src.statarb.backtesting.validation import validate_price_data
from src.statarb.backtesting.walk_forward import select_by_fold, walk_forward
from src.statarb.data.storage import load_prices, save_prices
from src.statarb.research.hedge_models import MODELS


def load(args):
    sectors = None
    if args.csv:
        prices = load_prices(args.csv)
    else:
        universe = pd.read_csv("data/sp500_constituents.csv")
        universe["Symbol"] = universe["Symbol"].str.replace(".", "-", regex=False)
        sectors = dict(zip(universe["Symbol"], universe["GICS Sector"]))
        cache = Path(f"data/cache/sp500_{args.start}_{args.end}.csv")
        if cache.exists():
            prices = load_prices(cache)
        else:
            # Not download_prices: it rejects the whole batch if one ticker fails.
            prices = yf.download(list(sectors), start=args.start, end=args.end,
                                 auto_adjust=True, progress=False)["Close"]
            prices = prices.dropna(how="all").dropna(axis=1, how="all")
            if prices.empty:
                raise SystemExit("Download failed: no data from Yahoo.")
            prices.index.name = "Date"
            save_prices(prices, cache)
    validate_price_data(prices.dropna(axis=1, how="all"))
    # Complete histories only: simple, but adds survivorship bias.
    complete = prices.dropna(axis=1)
    print(f"{complete.shape[1]}/{prices.shape[1]} tickers, {len(complete)} days")
    return complete, sectors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="use a local price CSV instead of S&P 500")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2026-01-01")
    parser.add_argument("--train", type=int, default=504)
    parser.add_argument("--test", type=int, default=126)
    parser.add_argument("--fdr", type=float, default=0.05)
    parser.add_argument("--max-pairs", type=int, default=10)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    prices, sectors = load(args)
    selections = select_by_fold(prices, args.train, args.test, sectors=sectors,
                                fdr=args.fdr, max_pairs=args.max_pairs)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    pd.DataFrame(
        [{"test_start": prices.index[fold[1]], **pair}
         for fold, pairs in selections for pair in pairs],
        columns=["test_start", "a", "b", "q_value", "half_life"],
    ).to_csv(out / "selected_pairs.csv", index=False)

    summary, grids = [], []
    for model in MODELS:
        result = walk_forward(prices, selections, model, max_pairs=args.max_pairs)
        result["equity_curve"].to_csv(out / f"equity_{model}.csv")
        result["trades"].to_csv(out / f"trades_{model}.csv", index=False)
        summary.append({"model": model, "total_return": result["total_return"],
                        "trades": len(result["trades"]),
                        **result["performance_metrics"]})
        regime_report(result["equity_curve"], prices).to_csv(out / f"regimes_{model}.csv")
        grids.append(parameter_grid(prices, selections, model,
                                    max_pairs=args.max_pairs))

    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    pd.concat(grids).to_csv(out / "robustness.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
