# AI Stock Predictor

A small command-line machine learning stock predictor. It builds technical features from historical OHLCV data, trains a ridge regression model, backtests on the most recent portion of the series, and prints a next-period forecast.

This project is for education and experimentation only. It is not financial advice, and it should not be used as the sole basis for trades.

## What It Does

- Accepts a local CSV, generated demo data, or optional live ticker data through `yfinance`.
- Predicts the next `N` trading-day return.
- Prints predicted close, expected return, signal, confidence score, and backtest metrics.
- Saves backtest predictions to CSV when requested.
- Creates a self-contained HTML portfolio report that compares model signals against buy-and-hold.

## Files

- `stock_ai_predictor.py` - predictor CLI and model implementation.
- `requirements.txt` - Python package list.
- `sample_prices.csv` - small generated sample dataset for quick local testing.

## Quick Start

Run the generated demo:

```powershell
python stock_ai_predictor.py --demo
```

Run against the included sample CSV:

```powershell
python stock_ai_predictor.py --csv sample_prices.csv --save-predictions predictions.csv
```

Create an interactive visual report with a starting amount:

```powershell
python stock_ai_predictor.py --csv sample_prices.csv --starting-cash 25000 --trade-cost-bps 2 --html-report sample_report.html
```

Run against a live ticker after installing `yfinance`:

```powershell
pip install -r requirements.txt
python stock_ai_predictor.py --ticker AAPL --period 5y
```

If `python` is not on PATH in this Codex workspace, this bundled runtime worked during verification:

```powershell
C:\Users\hisra\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe stock_ai_predictor.py --demo
```

Using that same bundled runtime for the visual report:

```powershell
C:\Users\hisra\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe stock_ai_predictor.py --csv sample_prices.csv --starting-cash 25000 --html-report sample_report.html
```

## CSV Format

The CSV should include these columns:

```csv
Date,Open,High,Low,Close,Volume
```

If `Open`, `High`, `Low`, or `Volume` are missing, the tool fills conservative defaults from `Close`, but a full OHLCV file is better.

## How The Model Works

The model uses price returns, moving average ratios, volatility, RSI, volume ratio, and daily range features. It trains only on the older portion of the data and tests on the newest portion to avoid random train/test leakage.

Signals are based on the predicted return:

- `BUY`: predicted return is above the threshold.
- `SELL`: predicted return is below the negative threshold.
- `HOLD`: predicted return is inside the neutral band.

The default threshold is `0.002`, or 0.2%.

## Visual Report

Use `--html-report` to create an interactive browser report. It includes:

- Model strategy value vs buy-and-hold value.
- BUY and SELL signal markers.
- Starting amount input so you can rescale the backtest instantly.
- Final values, returns, excess return, drawdown, market exposure, and trade count.

The portfolio simulation uses a simple long/cash rule:

- `BUY` moves into the stock.
- `SELL` moves to cash.
- `HOLD` keeps the current position.

Use `--trade-cost-bps` to subtract transaction costs whenever the simulated position changes.

## Important Limitations

Markets are noisy and regime-dependent. This predictor is a compact educational baseline, not a professional trading system. Before using any forecast in real trading research, add transaction costs, slippage, walk-forward validation, risk controls, position sizing, and out-of-sample testing across multiple tickers.
