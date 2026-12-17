# AI Stock Predictor

A Python command-line tool for testing long/cash strategies and forecasting returns with ridge regression. All orders are simulated. The program has no brokerage execution path.

**[Read the audit and backtest results](AUDIT.md)** for the four-ETF comparison, including trading costs, losing periods and uncertainty. The included demo and sample prices are synthetic.

## Quick start

Use Python 3.10 or later. The research run used Python 3.12, NumPy 2.3.5 and pandas 2.2.3. The optional online path uses yfinance.

```powershell
python -m pip install -r requirements.txt
python -m unittest -v
python stock_ai_predictor.py --demo
python stock_ai_predictor.py --csv sample_prices.csv --starting-cash 25000 --html-report portfolio.html --save-predictions forecasts.csv
python stock_ai_predictor.py --ticker SPY --period 5y --horizon 5 --trade-cost-bps 5
```

The forecast uses 16 features including returns, moving averages, volatility, volume, daily range and RSI. Training excludes targets that reach the first test date. The latest forecast uses the latest feature row and a separate refit on all known labels. The displayed strength is a heuristic based on error size. It has no calibrated probability interpretation.

The default forecast threshold is ±0.2%. BUY enters a long position, SELL moves to cash and HOLD preserves the current position. The forecast target is close to close. Trades occur at the next open, so strategy returns can differ from forecast returns. The HTML chart marks non-neutral signals, including repeated signals. The fill count includes changes in position and final liquidation.

## Compare strategies

Use adjusted daily OHLCV files named by ticker, with dates in YYYY-MM-DD format. Alternatively, download adjusted histories through yfinance. Data revisions, providers and dividend conventions can change results.

```powershell
python compare_strategies.py --tickers SPY QQQ IWM DIA --ledger
python risk_check.py runs/holdout_ledger.csv
```

To rerun with your own data, use the following commands. Run validation alone before evaluating any new rules. Reserve fresh dates for new research since the published holdout has already been examined.

```powershell
python compare_strategies.py SPY.csv QQQ.csv IWM.csv DIA.csv --validation-only
python compare_strategies.py SPY.csv QQQ.csv IWM.csv DIA.csv --history 2018-07-01 --start 2020-01-01 --split 2024-01-01 --end 2026-12-15 --ledger
```

Results go to `runs/` by default. Set `--output` to a new directory to keep runs separate. Each run writes input file hashes, period summaries and annual returns. The optional daily ledgers include the decision date, next execution date, position, fills and net wealth multiple. Annual returns compound through each window with no January reset. The research runner starts equally funded positions in cash at the beginning of each evaluation period. A HOLD at the start leaves that allocation in cash.

### Data requirements

- CSV columns are `Date,Open,High,Low,Close,Volume`. Use one instrument per file and matching trading calendars. Verify trading dates, splits, distributions and adjustment status before running.
- For raw prices without splits, pass `--dividends div.csv` with columns `Symbol,Date,Dividend` giving ex-date and cash per share. Use this option only with a complete distribution history for every input. The ledger then uses rescaled prices for consistent returns. Do not apply this option to adjusted prices.
- The standalone forecast supports close-only data using neutral volume and range features. Portfolio simulation requires observed opens. Supply at least 130 sessions for a one-day forecast, more for longer horizons and at least 303 sessions before the research start date.
- Model evaluation uses a fixed chronological split in the standalone CLI. The comparison also tests expanding training windows with refits every 21 sessions.

Use the results for research only. Historical profits do not establish future profitability.
