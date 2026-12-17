"""Paired moving-block bootstrap of the chosen strategy versus buy and hold."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def compare(ledger, candidate, cost=5, block=21, draws=5000):
    subset = ledger.loc[(ledger.cost_bps == cost)
                        & ledger.strategy.isin([candidate, "buy_hold"])]
    curves = subset.pivot(index="date", columns=["strategy", "symbol"],
                          values="strategy_multiplier").sort_index()
    if (curves.isna().any().any() or len(curves) < block or block <= 0
            or set(curves[candidate]) != set(curves["buy_hold"])):
        raise ValueError("Need matching daily portfolios and at least one block.")
    wealth = curves.T.groupby(level="strategy").mean().T
    daily = wealth.div(wealth.shift(fill_value=1)) - 1
    returns = daily[[candidate, "buy_hold"]].to_numpy()
    rng = np.random.default_rng(42)
    n = len(returns)
    starts = rng.integers(0, n - block + 1, (draws, (n + block - 1) // block))
    indices = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    sample = returns[indices]
    means = sample.mean(axis=1)
    sharpe = np.sqrt(252) * means / sample.std(axis=1, ddof=1)
    return {
        "annualized_mean_difference": np.quantile(252 * (means[:, 0] - means[:, 1]), [0.025, 0.975]),
        "sharpe_difference": np.quantile(sharpe[:, 0] - sharpe[:, 1], [0.025, 0.975]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--candidate", default="rsi_dip")
    args = parser.parse_args()
    for bps in (5, 10):
        print(bps, compare(pd.read_csv(args.ledger), args.candidate, bps))
