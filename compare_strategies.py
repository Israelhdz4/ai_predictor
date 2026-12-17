"""Compare pre-defined long/cash signals using a chronological split."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from stock_ai_predictor import (
    FEATURE_COLUMNS, RidgeReturnModel, add_features, backtest, load_csv, load_yfinance,
    max_drawdown, rsi, signal,
)


def prepare(path: Path, dividends: pd.DataFrame | None) -> pd.DataFrame:
    """Accept adjusted OHLCV or raw split-free bars plus cash distributions."""
    prices = load_csv(path)
    if dividends is not None:
        events = dividends.loc[dividends.Symbol == path.stem, ["Date", "Dividend"]]
        if events.Date.isna().any() or not np.isfinite(events.Dividend).all():
            raise ValueError(f"Invalid distribution data for {path.stem}")
        events = events.drop_duplicates().set_index("Date").Dividend
        if events.empty or events.index.has_duplicates:
            raise ValueError(f"Missing or conflicting distribution data for {path.stem}")
        events = events.loc[events.index.to_series().between(prices.Date.min(), prices.Date.max())]
        if not events.index.isin(prices.Date).all():
            raise ValueError(f"Unmatched ex-date for {path.stem}")
        cash = prices.Date.map(events).fillna(0.0)
        # Rescale today's and later prices for each ex-dividend gap.
        # Ratios match back-adjustment without changing past observations.
        ratio = cash / prices.Close.shift()
        if (ratio >= 1).any() or (cash < 0).any():
            raise ValueError("Invalid distribution")
        factor = (1 / (1 - ratio.fillna(0))).cumprod()
        cols = ["Open", "High", "Low", "Close"]
        prices[cols] = prices[cols].mul(factor, axis=0)
    return prices


def ridge_signals(features, first, horizon, refit):
    """Forecast on each decision date with strictly earlier label dates."""
    x = features[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = features.Close.shift(-horizon) / features.Close - 1
    forecasts = []
    stop = len(features) - 1  # final close cannot generate another fill
    for start in range(first, stop, refit or stop):
        end = start - horizon
        if end < 100:
            raise ValueError("Need more history for model training.")
        model = RidgeReturnModel(8).fit(x[:end], y.iloc[:end].to_numpy())
        forecasts.extend(model.predict(x[start:min(start + (refit or stop), stop)]))
    return [signal(r, 0.002) for r in forecasts]


def strategies(prices, start, end):
    data = add_features(prices.loc[prices.Date <= end], 1)
    data["signal_date"] = data.Date.shift()
    sessions = data.loc[data.Date >= start].copy()
    if len(sessions) < 2 or sessions.index[0] < 253:
        raise ValueError("Need at least 303 prior sessions and two evaluation sessions.")
    first = sessions.index[0] - 1
    close = data.Close
    sma = close.rolling(200).mean()
    fast = close.rolling(50).mean()
    oscillator = rsi(close, 2)
    # Determine signals at the close, then align them with the next open.
    def rule(buy, sell):
        values = np.select([buy, sell], ["BUY", "SELL"], default="HOLD")
        return values[first:-1]

    signals = {
        "buy_hold": "BUY",
        "sma200": rule(close > sma, close <= sma),
        "buffered200": rule(close > 1.02 * sma, close < 0.98 * sma),
        "cross50_200": rule(fast > sma, fast <= sma),
        "momentum252": rule(close > close.shift(252), close <= close.shift(252)),
        "rsi_dip": rule((oscillator < 10) & (close > sma), (oscillator > 70) | (close <= sma)),
        "ridge_fixed": ridge_signals(data, first, 1, None),
    }
    for horizon in (1, 5, 20):
        signals[f"ridge_walk_{horizon}"] = ridge_signals(data, first, horizon, 21)
    return sessions, pd.DataFrame(signals, index=sessions.index)


def stats(curve):
    daily = curve.div(curve.shift(fill_value=1)) - 1
    return {
        "return": curve.iloc[-1] - 1,
        "cagr": curve.iloc[-1] ** (252 / len(curve)) - 1,
        "max_drawdown": max_drawdown(curve),
        "sharpe": np.sqrt(252) * daily.mean() / daily.std() if daily.std() > 0 else 0.0,
    }


def evaluate(markets, start, end, costs=(5, 10), ledger=None):
    records, annual = [], []
    universe = {}
    for symbol, prices in markets.items():
        sessions, signals = strategies(prices, start, end)
        for name, orders in signals.items():
            for bps in costs:
                result = backtest(sessions, orders, bps)
                if ledger is not None:
                    # A local audit trail for checking individual fills.
                    ledger.append(result.assign(
                        symbol=symbol, strategy=name, cost_bps=bps, open=sessions.Open,
                        signal_date=sessions.signal_date
                    ))
                curve = result.strategy_multiplier.set_axis(pd.DatetimeIndex(sessions.Date))
                parts = universe.setdefault((name, bps), {})
                if parts and not curve.index.equals(next(iter(parts.values())).index):
                    raise ValueError("Execution calendars must match across symbols.")
                parts[symbol] = curve
                records.append(dict(strategy=name, cost_bps=bps, symbol=symbol,
                                    fills=result.trades.sum(), exposure=result.position.mean(),
                                    **stats(curve)))
    for (name, bps), parts in universe.items():
        # Equal starting dollars per sleeve. No free daily rebalancing.
        curve = pd.DataFrame(parts).mean(axis=1)
        rows = [r for r in records if r["strategy"] == name and r["cost_bps"] == bps]
        records.append(dict(strategy=name, cost_bps=bps, symbol="PORTFOLIO",
                            fills=sum(r["fills"] for r in rows),
                            exposure=np.mean([r["exposure"] for r in rows]), **stats(curve)))
        previous = 1.0
        for year, values in curve.groupby(curve.index.year):
            annual.append(dict(strategy=name, cost_bps=bps, year=year,
                               total_return=values.iloc[-1] / previous - 1))
            previous = values.iloc[-1]
    return pd.DataFrame(records), pd.DataFrame(annual)


def select_candidate(results):
    base = results.loc[results.cost_bps.eq(5) & results.strategy.ne("buy_hold")]
    profitable = base.loc[base.symbol.ne("PORTFOLIO")].groupby("strategy")["return"].apply(
        lambda returns: (returns > 0).mean() >= 0.75
    )
    eligible = base.loc[base.symbol.eq("PORTFOLIO") & base["return"].gt(0)
                        & base.strategy.isin(profitable[profitable].index)]
    return None if eligible.empty else eligible.loc[eligible.sharpe.idxmax(), "strategy"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*", help="One SYMBOL.csv per ETF")
    parser.add_argument("--tickers", nargs="+", help="Download adjusted yfinance histories instead")
    parser.add_argument("--ledger", action="store_true", help="Export every position and fill count")
    parser.add_argument("--dividends", type=Path, help="Symbol,Date,Dividend by ex-date for raw bars")
    parser.add_argument("--history", type=pd.Timestamp, default="2018-07-01")
    parser.add_argument("--start", type=pd.Timestamp, default="2020-01-01")
    parser.add_argument("--split", type=pd.Timestamp, default="2024-01-01")
    parser.add_argument("--end", type=pd.Timestamp, default="2026-12-15")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if not args.history < args.start < args.split <= args.end:
        parser.error("Expected history < start < split <= end.")
    if bool(args.tickers) == bool(args.files):
        parser.error("Choose CSV files or --tickers.")
    if args.tickers:
        if args.dividends:
            parser.error("Downloaded prices already include dividend adjustments.")
        if any(not ticker.isalnum() for ticker in args.tickers):
            parser.error("Use alphanumeric ticker symbols or supply CSVs.")
        args.files = [args.output / "data" / (ticker.upper() + ".csv") for ticker in args.tickers]
    if len(set(f.stem for f in args.files)) != len(args.files) or any(
            f.stem == "PORTFOLIO" for f in args.files):
        parser.error("Use unique symbols, excluding PORTFOLIO.")
    if args.tickers:
        for path in args.files:
            prices = load_yfinance(path.stem, "max")
            path.parent.mkdir(exist_ok=True, parents=True)
            prices.loc[prices.Date.between(args.history, args.end)].to_csv(path, index=False)
    events = None
    if args.dividends:
        events = pd.read_csv(args.dividends, parse_dates=["Date"])
    markets = {}
    for path in sorted(args.files):
        data = prepare(path, events)
        markets[path.stem] = data.loc[data.Date >= args.history].reset_index(drop=True)
    args.output.mkdir(exist_ok=True, parents=True)
    paths = args.files + ([args.dividends] if args.dividends else [])
    hashes = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(paths)]
    (args.output / "inputs.sha256").write_text("\n".join(hashes) + "\n", encoding="utf-8")
    periods = [("validation", args.start, args.split - pd.Timedelta(days=1))]
    if not args.validation_only:
        periods.append(("holdout", args.split, args.end))
    for label, start, end in periods:
        ledger = [] if args.ledger else None
        summary, annual = evaluate(markets, start, end, ledger=ledger)
        if ledger is not None:
            pd.concat(ledger).to_csv(args.output / f"{label}_ledger.csv", index=False)
        summary.to_csv(args.output / f"{label}.csv", index=False, float_format="%.8f")
        annual.to_csv(args.output / f"{label}_annual.csv", index=False, float_format="%.8f")
        print(label, summary.loc[summary.symbol.eq("PORTFOLIO")].round(4).to_string(index=False))
        if label == "validation":
            print("Selected on validation:", select_candidate(summary))


if __name__ == "__main__":
    main()
