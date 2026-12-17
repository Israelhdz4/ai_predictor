"""A small ML stock predictor for CSV, demo, or optional yfinance data.

This is an educational forecasting tool. It is not financial advice.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "return_1d",
    "return_2d",
    "return_5d",
    "return_10d",
    "return_20d",
    "sma_5_ratio",
    "sma_10_ratio",
    "sma_20_ratio",
    "sma_50_ratio",
    "volatility_5d",
    "volatility_10d",
    "volatility_20d",
    "rsi_14_scaled",
    "volume_20_ratio",
    "range_ratio",
    "close_position",
]


@dataclass
class ModelResult:
    model: "RidgeReturnModel"
    frame: pd.DataFrame
    test_frame: pd.DataFrame
    feature_columns: list[str]
    horizon: int
    threshold: float
    metrics: dict[str, float]
    next_prediction: dict[str, object]


class RidgeReturnModel:
    """Ridge regression with feature standardization and closed-form fit."""

    def __init__(self, alpha: float = 8.0) -> None:
        self.alpha = alpha
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RidgeReturnModel":
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0

        x_scaled = (x - self.mean_) / self.scale_
        design = np.c_[np.ones(len(x_scaled)), x_scaled]

        penalty = np.eye(design.shape[1]) * self.alpha
        penalty[0, 0] = 0.0
        self.coef_ = np.linalg.pinv(design.T @ design + penalty) @ design.T @ y
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None or self.coef_ is None:
            raise RuntimeError("Model must be fitted before prediction.")
        x_scaled = (x - self.mean_) / self.scale_
        design = np.c_[np.ones(len(x_scaled)), x_scaled]
        return design @ self.coef_


def load_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    return normalize_market_frame(frame, source=str(path))


def load_yfinance(ticker: str, period: str) -> pd.DataFrame:
    try:
        import yfinance as yf  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "Live ticker download requires yfinance. Install it with: "
            "pip install yfinance"
        ) from exc

    frame = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if frame.empty:
        raise SystemExit(f"No price data returned for ticker {ticker!r}.")

    frame = frame.reset_index()
    return normalize_market_frame(frame, source=ticker)


def make_demo_data(rows: int = 900, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=rows)

    trend = np.linspace(0.0002, 0.0007, rows)
    cycle = np.sin(np.linspace(0, 20 * np.pi, rows)) * 0.004
    noise = rng.normal(0, 0.016, rows)
    returns = trend + cycle + noise
    close = 100 * np.exp(np.cumsum(returns))

    intraday = rng.uniform(0.002, 0.025, rows)
    high = close * (1 + intraday)
    low = close * (1 - intraday * rng.uniform(0.6, 1.0, rows))
    open_ = close / (1 + rng.normal(0, 0.006, rows))
    volume = rng.integers(1_000_000, 5_500_000, rows)

    return pd.DataFrame(
        {
            "Date": dates,
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        }
    )


def normalize_market_frame(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = [
            "_".join(str(part) for part in col if str(part)) for col in frame.columns
        ]

    renamed = {column: str(column).strip().title().replace(" ", "_") for column in frame}
    frame = frame.rename(columns=renamed)

    date_col = first_existing(frame, ["Date", "Datetime", "Time", "Timestamp"])
    close_col = first_existing(frame, ["Close", "Adj_Close", "Close_"])
    required = {
        "Open": first_existing(frame, ["Open", "Open_"], required=False),
        "High": first_existing(frame, ["High", "High_"], required=False),
        "Low": first_existing(frame, ["Low", "Low_"], required=False),
        "Close": close_col,
        "Volume": first_existing(frame, ["Volume", "Volume_"], required=False),
    }

    if date_col is None:
        if not isinstance(frame.index, pd.DatetimeIndex):
            raise SystemExit(f"{source} needs a Date column or DatetimeIndex.")
        frame = frame.rename_axis("Date").reset_index()
        date_col = "Date"
    if close_col is None:
        raise SystemExit(f"{source} must contain a Close or Adj Close column.")

    normalized = pd.DataFrame()
    normalized["Date"] = pd.to_datetime(frame[date_col], errors="coerce")
    normalized["Close"] = pd.to_numeric(frame[required["Close"]], errors="coerce")

    for column in ["Open", "High", "Low"]:
        source_col = required[column]
        if source_col is None:
            normalized[column] = normalized["Close"]
        else:
            normalized[column] = pd.to_numeric(frame[source_col], errors="coerce")

    volume_col = required["Volume"]
    if volume_col is None:
        normalized["Volume"] = 0.0
    else:
        normalized["Volume"] = pd.to_numeric(frame[volume_col], errors="coerce")

    if normalized.Date.isna().any() or normalized.Date.duplicated().any():
        raise SystemExit(f"{source} has invalid or duplicate dates.")
    values = normalized[["Open", "High", "Low", "Close", "Volume"]]
    if (not np.isfinite(values.to_numpy(dtype=float)).all()
            or (values.iloc[:, :4] <= 0).any().any() or (normalized.Volume < 0).any()):
        raise SystemExit(f"{source} needs finite positive prices and nonnegative volume.")
    normalized = normalized.sort_values("Date")
    normalized.attrs["has_open"] = required["Open"] is not None
    normalized = normalized.reset_index(drop=True)

    if len(normalized) < 130:
        raise SystemExit(
            f"{source} has {len(normalized)} usable rows; at least 130 are needed."
        )

    return normalized


def first_existing(
    frame: pd.DataFrame, candidates: list[str], required: bool = True
) -> str | None:
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    for candidate in candidates:
        prefix = f"{candidate}_"
        for column in frame.columns:
            if str(column).startswith(prefix):
                return str(column)
    if required:
        return None
    return None


def add_features(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    data = frame.copy()
    close = data["Close"]
    returns = close.pct_change()

    for days in [1, 2, 5, 10, 20]:
        data[f"return_{days}d"] = close.pct_change(days)

    for window in [5, 10, 20, 50]:
        data[f"sma_{window}_ratio"] = close / close.rolling(window).mean() - 1

    for window in [5, 10, 20]:
        data[f"volatility_{window}d"] = returns.rolling(window).std()

    data["rsi_14_scaled"] = (rsi(close, 14) - 50) / 50

    volume_mean = data["Volume"].rolling(20).mean().replace(0, np.nan)
    data["volume_20_ratio"] = (data["Volume"] / volume_mean - 1).fillna(0.0)

    data["range_ratio"] = (data["High"] - data["Low"]) / data["Close"]
    span = (data["High"] - data["Low"]).replace(0, np.nan)
    data["close_position"] = ((data["Close"] - data["Low"]) / span).clip(0, 1).fillna(0.5)

    data["target_return"] = data["Close"].shift(-horizon) / data["Close"] - 1
    data["target_close"] = data["Close"].shift(-horizon)
    data["target_date"] = data["Date"].shift(-horizon)
    # Keep the unlabeled tail for current forecasts and next-session fills.
    return data.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)


def rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    movement = gain + loss
    return (100 * gain / movement).mask(movement == 0, 50.0)


def train_predictor(
    prices: pd.DataFrame,
    horizon: int = 1,
    test_size: float = 0.25,
    alpha: float = 8.0,
    threshold: float = 0.002,
) -> ModelResult:
    if horizon < 1:
        raise SystemExit("--horizon must be at least 1.")
    if not 0.1 <= test_size <= 0.5:
        raise SystemExit("--test-size must be between 0.1 and 0.5.")

    if not np.isfinite(alpha) or alpha < 0 or not np.isfinite(threshold) or threshold < 0:
        raise SystemExit("Alpha and threshold must be finite and nonnegative.")
    features = add_features(prices, horizon=horizon)
    data = features.dropna(subset=["target_return"])
    if len(data) < 80:
        raise SystemExit("Not enough feature rows after indicators were calculated.")

    split_at = int(len(data) * (1 - test_size))
    test = data.iloc[split_at:].copy()
    train = data.loc[data.target_date < test.Date.iloc[0]]
    if len(train) < 30:
        raise SystemExit("Too few mature training labels. Use more history or a shorter horizon.")

    x_train = train[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train["target_return"].to_numpy(dtype=float)
    y_test = test["target_return"].to_numpy(dtype=float)

    model = RidgeReturnModel(alpha=alpha).fit(x_train, y_train)
    features.loc[split_at:, "backtest_prediction"] = model.predict(
        features.iloc[split_at:][FEATURE_COLUMNS].to_numpy(dtype=float)
    )
    test["predicted_return"] = features.loc[test.index, "backtest_prediction"]
    test["predicted_close"] = test["Close"] * (1 + test["predicted_return"])
    test["signal"] = test["predicted_return"].apply(lambda value: signal(value, threshold))

    metrics = score_predictions(y_test, test["predicted_return"].to_numpy(dtype=float))
    metrics["test_rows"] = float(len(test))
    metrics["train_rows"] = float(len(train))

    # Refit only after scoring the frozen model, using all labels known today.
    model = RidgeReturnModel(alpha).fit(
        data[FEATURE_COLUMNS].to_numpy(dtype=float), data.target_return.to_numpy()
    )
    latest_features = features.iloc[[-1]][FEATURE_COLUMNS].to_numpy(dtype=float)
    predicted_return = float(model.predict(latest_features)[0])
    last_close = float(prices.iloc[-1]["Close"])
    predicted_close = last_close * (1 + predicted_return)
    confidence = confidence_from_error(predicted_return, metrics["return_mae"])

    next_prediction = {
        "last_date": prices.iloc[-1]["Date"].date().isoformat(),
        "last_close": last_close,
        "forecast_horizon_days": horizon,
        "predicted_return": predicted_return,
        "predicted_close": predicted_close,
        "signal": signal(predicted_return, threshold),
        "confidence": confidence,
    }

    return ModelResult(
        model=model,
        frame=features,
        test_frame=test,
        feature_columns=FEATURE_COLUMNS,
        horizon=horizon,
        threshold=threshold,
        metrics=metrics,
        next_prediction=next_prediction,
    )


def score_predictions(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = predicted - actual
    direction_actual = actual > 0
    direction_predicted = predicted > 0

    always_up_accuracy = float(direction_actual.mean())
    always_down_accuracy = 1 - always_up_accuracy

    return {
        "return_mae": float(np.mean(np.abs(errors))),
        "return_rmse": float(np.sqrt(np.mean(errors**2))),
        "direction_accuracy": float(np.mean(direction_actual == direction_predicted)),
        "baseline_direction_accuracy": max(always_up_accuracy, always_down_accuracy),
    }


def confidence_from_error(predicted_return: float, mae: float) -> float:
    if mae <= 0:
        return 0.5
    strength = abs(predicted_return) / (mae * 2.5)
    return float(np.clip(0.5 + strength * 0.35, 0.5, 0.9))


def signal(predicted_return: float, threshold: float) -> str:
    if predicted_return >= threshold:
        return "BUY"
    if predicted_return <= -threshold:
        return "SELL"
    return "HOLD"


def save_predictions(result: ModelResult, output_path: Path) -> None:
    output = result.test_frame[
        [
            "Date",
            "Close",
            "target_date",
            "target_close",
            "target_return",
            "predicted_close",
            "predicted_return",
            "signal",
        ]
    ].copy()
    output.to_csv(output_path, index=False)


def backtest(sessions: pd.DataFrame, signals: pd.Series, cost_bps: float) -> pd.DataFrame:
    """Signals from the preceding close, indexed by execution day.

    Hold yesterday's shares across the gap, rebalance at the open, mark at
    the close and liquidate on the final close. Cash earns zero.
    """
    if not np.isfinite(cost_bps) or not 0 <= cost_bps < 10_000:
        raise ValueError("Cost must be finite and in [0, 10000) bps.")
    if not sessions.attrs.get("has_open", True):
        raise ValueError("Backtesting needs observed Open prices.")
    if (sessions.empty or not signals.index.equals(sessions.index)
            or not signals.isin(["BUY", "SELL", "HOLD"]).all()):
        raise ValueError("Supply one aligned BUY, SELL or HOLD per execution date.")
    position = signals.map({"BUY": 1, "SELL": 0}).ffill().fillna(0).astype(int)
    prior = position.shift(fill_value=0)
    changes = (position - prior).abs()
    fee = 1 - cost_bps / 10_000
    gap = (sessions.Open / sessions.Close.shift()).fillna(1.0)
    intraday = sessions.Close / sessions.Open
    growth = gap.where(prior == 1, 1.0) * fee ** changes * intraday.where(position == 1, 1.0)
    growth.iloc[-1] *= fee ** int(position.iloc[-1])
    changes.iloc[-1] += position.iloc[-1]
    return pd.DataFrame({
        "date": sessions.Date.dt.strftime("%Y-%m-%d"),
        "close": sessions.Close,
        "signal": signals,
        "position": position,
        "trades": changes,
        "strategy_multiplier": growth.cumprod(),
    })


def simulate_portfolio(
    result: ModelResult,
    starting_cash: float = 10_000.0,
    trade_cost_bps: float = 5.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    if not np.isfinite(starting_cash) or starting_cash <= 0:
        raise SystemExit("--starting-cash must be positive and finite.")
    # The forecast horizon describes the label. Each trading day earns
    # exactly one day's P&L, even when successive labels overlap.
    first = result.test_frame.index[0]
    sessions = result.frame.iloc[first + 1:].reset_index(drop=True)
    decisions = result.frame.iloc[first:-1]
    # Never use the final refit in the backtest. Use frozen forecasts for
    # the entire execution window, including the unscored tail.
    returns = decisions["backtest_prediction"].to_numpy()
    signals = pd.Series([signal(value, result.threshold) for value in returns])
    try:
        equity = backtest(sessions, signals, trade_cost_bps)
        benchmark = backtest(sessions, pd.Series("BUY", index=sessions.index), trade_cost_bps)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    equity["signal_date"] = decisions.Date.dt.strftime("%Y-%m-%d").to_numpy()
    equity["predicted_return"] = returns
    equity["buy_hold_multiplier"] = benchmark.strategy_multiplier
    equity["strategy_value"] = starting_cash * equity.strategy_multiplier
    equity["buy_hold_value"] = starting_cash * equity.buy_hold_multiplier
    strategy_value = equity.strategy_value.iloc[-1]
    buy_hold_value = equity.buy_hold_value.iloc[-1]
    trades = equity.trades.sum()
    metrics = {
        "starting_cash": starting_cash,
        "final_strategy_value": float(strategy_value),
        "final_buy_hold_value": float(buy_hold_value),
        "strategy_return": float(strategy_value / starting_cash - 1),
        "buy_hold_return": float(buy_hold_value / starting_cash - 1),
        "excess_return": float((strategy_value - buy_hold_value) / starting_cash),
        "max_drawdown": max_drawdown(equity["strategy_multiplier"]),
        "buy_hold_max_drawdown": max_drawdown(equity["buy_hold_multiplier"]),
        "trades": float(trades),
        "market_exposure": float(equity["position"].mean()) if len(equity) else 0.0,
        "trade_cost_bps": trade_cost_bps,
    }
    return equity, metrics


def max_drawdown(series: pd.Series) -> float:
    """Worst decline of a wealth multiple, including the starting value of 1."""
    running_peak = series.cummax().clip(lower=1.0)
    drawdown = series / running_peak - 1
    return float(drawdown.min())


def save_html_report(
    result: ModelResult,
    label: str,
    output_path: Path,
    starting_cash: float,
    trade_cost_bps: float,
) -> None:
    equity, portfolio_metrics = simulate_portfolio(
        result,
        starting_cash=starting_cash,
        trade_cost_bps=trade_cost_bps,
    )

    payload = {
        "label": label,
        "horizon": result.horizon,
        "threshold": result.threshold,
        "metrics": result.metrics,
        "portfolio": portfolio_metrics,
        "prediction": result.next_prediction,
        "equity": equity.to_dict(orient="records"),
    }

    output_path.write_text(render_html_report(payload), encoding="utf-8")


def render_html_report(payload: dict[str, object]) -> str:
    payload_json = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    title = html.escape(str(payload["label"]))
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AI Stock Predictor Report</title>
  <style>
    :root {{
      color-scheme: light;
      --ink: #172126;
      --muted: #607078;
      --line: #d7e0df;
      --panel: #f7faf8;
      --buy: #0f8f62;
      --sell: #b63b47;
      --hold: #66737a;
      --model: #1769aa;
      --bench: #c26f20;
      --bg: #ffffff;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Arial, Helvetica, sans-serif;
      color: var(--ink);
      background: var(--bg);
    }}
    header {{
      padding: 28px 32px 18px;
      border-bottom: 1px solid var(--line);
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: clamp(24px, 4vw, 42px);
      line-height: 1.05;
      letter-spacing: 0;
    }}
    .subhead {{
      margin: 0;
      color: var(--muted);
      max-width: 980px;
      line-height: 1.45;
    }}
    main {{
      padding: 22px 32px 34px;
      display: grid;
      gap: 22px;
    }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      align-items: end;
      gap: 16px;
      padding: 16px;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
    }}
    label {{
      display: grid;
      gap: 6px;
      font-size: 13px;
      color: var(--muted);
      min-width: 190px;
    }}
    input {{
      border: 1px solid #aab8b6;
      border-radius: 6px;
      padding: 10px 12px;
      font-size: 16px;
      color: var(--ink);
      background: white;
    }}
    .stats {{
      display: grid;
      grid-template-columns: repeat(4, minmax(150px, 1fr));
      gap: 12px;
    }}
    .stat {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      min-height: 96px;
    }}
    .stat span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 10px;
      text-transform: uppercase;
    }}
    .stat strong {{
      display: block;
      font-size: clamp(22px, 3vw, 31px);
      line-height: 1.05;
    }}
    .positive {{ color: var(--buy); }}
    .negative {{ color: var(--sell); }}
    .chart-wrap {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
    }}
    .chart-head {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 10px;
    }}
    h2 {{
      margin: 0;
      font-size: 18px;
      letter-spacing: 0;
    }}
    .legend {{
      display: flex;
      gap: 14px;
      flex-wrap: wrap;
      color: var(--muted);
      font-size: 13px;
    }}
    .key {{
      width: 11px;
      height: 11px;
      display: inline-block;
      border-radius: 50%;
      margin-right: 6px;
      vertical-align: -1px;
    }}
    canvas {{
      width: 100%;
      height: 430px;
      display: block;
    }}
    .grid {{
      display: grid;
      grid-template-columns: minmax(0, 1.1fr) minmax(280px, .9fr);
      gap: 18px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    th, td {{
      padding: 10px 8px;
      border-bottom: 1px solid var(--line);
      text-align: right;
    }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ color: var(--muted); font-weight: 600; }}
    .note {{
      color: var(--muted);
      line-height: 1.45;
      font-size: 13px;
      margin: 0;
    }}
    @media (max-width: 820px) {{
      header, main {{ padding-left: 18px; padding-right: 18px; }}
      .stats, .grid {{ grid-template-columns: 1fr; }}
      canvas {{ height: 330px; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>AI Stock Predictor Report</h1>
    <p class="subhead">Dataset: {title}. Forecast horizon: {payload["horizon"]} session(s). Educational simulation only.</p>
  </header>
  <main>
    <section class="controls">
      <label>
        Starting amount
        <input id="startingCash" type="number" min="1" step="100" value="10000">
      </label>
      <label>
        Cost per side, basis points
        <input id="tradeCost" type="number" min="0" step="1" value="0" disabled>
      </label>
      <p class="note">The chart rescales from model multipliers, so changing the starting amount shows how the same backtest would look with a different bankroll.</p>
    </section>

    <section class="stats">
      <div class="stat"><span>Model final value</span><strong id="modelValue">$0</strong></div>
      <div class="stat"><span>Buy and hold final</span><strong id="benchValue">$0</strong></div>
      <div class="stat"><span>Model return</span><strong id="modelReturn">0%</strong></div>
      <div class="stat"><span>Excess vs buy and hold</span><strong id="excessReturn">0%</strong></div>
    </section>

    <section class="chart-wrap">
      <div class="chart-head">
        <h2>Portfolio Value Backtest</h2>
        <div class="legend">
          <span><i class="key" style="background: var(--model)"></i>Model strategy</span>
          <span><i class="key" style="background: var(--bench)"></i>Buy and hold</span>
          <span><i class="key" style="background: var(--buy)"></i>BUY</span>
          <span><i class="key" style="background: var(--sell)"></i>SELL</span>
        </div>
      </div>
      <canvas id="equityChart" width="1200" height="430"></canvas>
    </section>

    <section class="grid">
      <div class="chart-wrap">
        <div class="chart-head">
          <h2>Backtest Metrics</h2>
        </div>
        <table>
          <tbody id="metricRows"></tbody>
        </table>
      </div>
      <div class="chart-wrap">
        <div class="chart-head">
          <h2>Latest Forecast</h2>
        </div>
        <table>
          <tbody id="forecastRows"></tbody>
        </table>
        <p class="note">Signals execute at the next open. HOLD maintains exposure. Both portfolios pay costs on entry and exit, including liquidation at the last close.</p>
      </div>
    </section>
  </main>

  <script>
    const report = {payload_json};
    const equity = report.equity;
    const cashInput = document.getElementById('startingCash');
    const chart = document.getElementById('equityChart');
    const ctx = chart.getContext('2d');
    cashInput.value = Math.round(report.portfolio.starting_cash);
    document.getElementById('tradeCost').value = report.portfolio.trade_cost_bps;

    const money = new Intl.NumberFormat('en-US', {{
      style: 'currency',
      currency: 'USD',
      maximumFractionDigits: 0
    }});
    const pct = value => `${{(value * 100).toFixed(1)}}%`;

    function scaledRows() {{
      const startingCash = Math.max(1, Number(cashInput.value) || 1);
      return equity.map(row => ({{
        ...row,
        strategy_value_scaled: row.strategy_multiplier * startingCash,
        buy_hold_value_scaled: row.buy_hold_multiplier * startingCash
      }}));
    }}

    function setTone(element, value) {{
      element.classList.toggle('positive', value >= 0);
      element.classList.toggle('negative', value < 0);
    }}

    function updateStats(rows) {{
      const last = rows[rows.length - 1];
      const modelReturn = last.strategy_multiplier - 1;
      const benchReturn = last.buy_hold_multiplier - 1;
      const excess = modelReturn - benchReturn;

      document.getElementById('modelValue').textContent = money.format(last.strategy_value_scaled);
      document.getElementById('benchValue').textContent = money.format(last.buy_hold_value_scaled);
      document.getElementById('modelReturn').textContent = pct(modelReturn);
      document.getElementById('excessReturn').textContent = pct(excess);
      setTone(document.getElementById('modelReturn'), modelReturn);
      setTone(document.getElementById('excessReturn'), excess);
    }}

    function drawChart(rows) {{
      const dpr = window.devicePixelRatio || 1;
      const rect = chart.getBoundingClientRect();
      chart.width = Math.round(rect.width * dpr);
      chart.height = Math.round(rect.height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const width = rect.width;
      const height = rect.height;
      const pad = {{ left: 72, right: 18, top: 18, bottom: 44 }};
      const values = rows.flatMap(row => [row.strategy_value_scaled, row.buy_hold_value_scaled]);
      let min = Math.min(...values);
      let max = Math.max(...values);
      const span = Math.max(1, max - min);
      min -= span * 0.08;
      max += span * 0.08;

      const x = index => pad.left + (index / Math.max(1, rows.length - 1)) * (width - pad.left - pad.right);
      const y = value => pad.top + (1 - ((value - min) / (max - min))) * (height - pad.top - pad.bottom);

      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, width, height);
      ctx.strokeStyle = '#d7e0df';
      ctx.lineWidth = 1;
      ctx.fillStyle = '#607078';
      ctx.font = '12px Arial';

      for (let i = 0; i <= 4; i++) {{
        const value = min + ((max - min) * i / 4);
        const yy = y(value);
        ctx.beginPath();
        ctx.moveTo(pad.left, yy);
        ctx.lineTo(width - pad.right, yy);
        ctx.stroke();
        ctx.fillText(money.format(value), 8, yy + 4);
      }}

      function line(key, color) {{
        ctx.beginPath();
        rows.forEach((row, index) => {{
          const xx = x(index);
          const yy = y(row[key]);
          if (index === 0) ctx.moveTo(xx, yy);
          else ctx.lineTo(xx, yy);
        }});
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }}

      line('buy_hold_value_scaled', '#c26f20');
      line('strategy_value_scaled', '#1769aa');

      rows.forEach((row, index) => {{
        if (row.signal === 'HOLD') return;
        const xx = x(index);
        const yy = y(row.strategy_value_scaled);
        ctx.fillStyle = row.signal === 'BUY' ? '#0f8f62' : '#b63b47';
        ctx.beginPath();
        ctx.arc(xx, yy, 3.3, 0, Math.PI * 2);
        ctx.fill();
      }});

      const first = rows[0];
      const last = rows[rows.length - 1];
      ctx.fillStyle = '#607078';
      ctx.fillText(first.date, pad.left, height - 14);
      const text = last.date;
      ctx.fillText(text, width - pad.right - ctx.measureText(text).width, height - 14);
    }}

    function updateTables() {{
      const metrics = [
        ['Direction accuracy', pct(report.metrics.direction_accuracy)],
        ['Majority direction (hindsight)', pct(report.metrics.baseline_direction_accuracy)],
        ['Return MAE', pct(report.metrics.return_mae)],
        ['Strategy max drawdown', pct(report.portfolio.max_drawdown)],
        ['Buy and hold max drawdown', pct(report.portfolio.buy_hold_max_drawdown)],
        ['Trades', report.portfolio.trades.toFixed(0)],
        ['Market exposure', pct(report.portfolio.market_exposure)]
      ];
      document.getElementById('metricRows').innerHTML = metrics
        .map(([key, value]) => `<tr><td>${{key}}</td><td>${{value}}</td></tr>`)
        .join('');

      const pred = report.prediction;
      const forecast = [
        ['Last date', pred.last_date],
        ['Last close', money.format(pred.last_close)],
        ['Predicted close', money.format(pred.predicted_close)],
        ['Predicted return', pct(pred.predicted_return)],
        ['Signal', pred.signal],
        ['Signal strength (heuristic, not a probability)', pct(pred.confidence)]
      ];
      document.getElementById('forecastRows').innerHTML = forecast
        .map(([key, value]) => `<tr><td>${{key}}</td><td>${{value}}</td></tr>`)
        .join('');
    }}

    function render() {{
      const rows = scaledRows();
      updateStats(rows);
      drawChart(rows);
    }}

    cashInput.addEventListener('input', render);
    window.addEventListener('resize', render);
    updateTables();
    render();
  </script>
</body>
</html>
"""


def print_report(result: ModelResult, label: str) -> None:
    prediction = result.next_prediction
    metrics = result.metrics

    print("\nAI Stock Predictor")
    print("==================")
    print("Educational use only. This is not financial advice.\n")
    print(f"Dataset: {label}")
    print(f"Last close: ${prediction['last_close']:.2f} on {prediction['last_date']}")
    print(f"Forecast horizon: {prediction['forecast_horizon_days']} trading day(s)")
    print(f"Predicted close: ${prediction['predicted_close']:.2f}")
    print(f"Predicted return: {prediction['predicted_return'] * 100:.2f}%")
    print(f"Signal: {prediction['signal']}")
    print(f"Signal strength (heuristic, not a probability): {prediction['confidence'] * 100:.1f}%")

    print("\nBacktest")
    print("--------")
    print(f"Train rows: {metrics['train_rows']:.0f}")
    print(f"Test rows: {metrics['test_rows']:.0f}")
    print(f"Return MAE: {metrics['return_mae'] * 100:.2f}%")
    print(f"Return RMSE: {metrics['return_rmse'] * 100:.2f}%")
    print(f"Direction accuracy: {metrics['direction_accuracy'] * 100:.1f}%")
    print(
        "Majority direction (hindsight): "
        f"{metrics['baseline_direction_accuracy'] * 100:.1f}%"
    )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a small ML model to forecast a stock's next return."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path, help="CSV with Date/Open/High/Low/Close/Volume.")
    source.add_argument("--ticker", help="Ticker to download with optional yfinance.")
    source.add_argument("--demo", action="store_true", help="Run on generated demo data.")
    parser.add_argument("--period", default="5y", help="yfinance period, e.g. 1y, 5y, max.")
    parser.add_argument("--horizon", type=int, default=1, help="Trading days to forecast.")
    parser.add_argument("--test-size", type=float, default=0.25, help="Chronological test split.")
    parser.add_argument("--alpha", type=float, default=8.0, help="Ridge regularization strength.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.002,
        help="Return threshold for BUY/SELL instead of HOLD.",
    )
    parser.add_argument("--save-predictions", type=Path, help="Write backtest predictions CSV.")
    parser.add_argument(
        "--starting-cash",
        type=float,
        default=10_000.0,
        help="Starting cash for the portfolio visual/backtest.",
    )
    parser.add_argument(
        "--trade-cost-bps",
        type=float,
        default=5.0,
        help="Cost per side in basis points, including slippage (default 5).",
    )
    parser.add_argument(
        "--html-report",
        type=Path,
        help="Write a self-contained interactive HTML portfolio report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])

    if args.demo:
        prices = make_demo_data()
        label = "generated demo data"
    elif args.csv:
        prices = load_csv(args.csv)
        label = str(args.csv)
    else:
        prices = load_yfinance(args.ticker, args.period)
        label = f"{args.ticker} ({args.period})"

    result = train_predictor(
        prices,
        horizon=args.horizon,
        test_size=args.test_size,
        alpha=args.alpha,
        threshold=args.threshold,
    )

    print_report(result, label=label)

    if prices.attrs.get("has_open", True):
        _, stats = simulate_portfolio(result, args.starting_cash, args.trade_cost_bps)
        print(f"Net strategy: {stats['strategy_return']:.2%} | "
              f"Buy and hold: {stats['buy_hold_return']:.2%} | "
              f"Max drawdown: {stats['max_drawdown']:.2%} | "
              f"Fills: {stats['trades']:.0f} at {args.trade_cost_bps:g} bps")
    else:
        print("Portfolio skipped because Open prices are missing.")

    if args.save_predictions:
        save_predictions(result, args.save_predictions)
        print(f"\nSaved backtest predictions to {args.save_predictions}")

    if args.html_report:
        save_html_report(
            result,
            label=label,
            output_path=args.html_report,
            starting_cash=args.starting_cash,
            trade_cost_bps=args.trade_cost_bps,
        )
        print(f"Saved interactive report to {args.html_report}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
