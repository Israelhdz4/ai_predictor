import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import io
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import compare_strategies as research
import stock_ai_predictor as ai
import risk_check


class PredictorTests(unittest.TestCase):
    def test_current_features_and_purged_labels(self):
        data = ai.make_demo_data(400)
        for horizon in (1, 5, 20):
            result = ai.train_predictor(data, horizon)
            self.assertEqual(result.frame.Date.iloc[-1], data.Date.iloc[-1])
            self.assertTrue(result.frame.target_return.tail(horizon).isna().all())
            last = result.frame[ai.FEATURE_COLUMNS].tail(1).to_numpy()
            self.assertAlmostEqual(result.model.predict(last)[0],
                                   result.next_prediction["predicted_return"])
            allowed = result.frame.target_date < result.test_frame.Date.iloc[0]
            self.assertEqual(allowed.sum(), result.metrics["train_rows"])

    def test_future_prices_cannot_change_earlier_decisions(self):
        data = ai.make_demo_data(800)
        changed = data.copy()
        changed.loc[730:, ["Open", "High", "Low", "Close"]] *= 2
        a, b = [ai.train_predictor(d, 5) for d in (data, changed)]
        before = a.test_frame.Date < data.Date.iloc[730]
        np.testing.assert_allclose(a.test_frame.predicted_return[before],
                                   b.test_frame.predicted_return[before])
        orders = [research.strategies(d, data.Date.iloc[400], data.Date.iloc[-1])[1]
                  for d in (data, changed)]
        pd.testing.assert_frame_equal(orders[0].iloc[:331], orders[1].iloc[:331])

    def test_overnight_and_exit_costs(self):
        sessions = pd.DataFrame({
            "Date": pd.date_range("2021-01-01", periods=4),
            "Open": [50, 100, 150, 125], "Close": [60, 120, 90, 200],
        })
        orders = pd.Series(["HOLD", "BUY", "SELL", "BUY"])
        equity = ai.backtest(sessions, orders, 10)
        fee = 0.999
        np.testing.assert_allclose(equity.strategy_multiplier,
                                   [1, 1.2 * fee, 1.5 * fee**2, 2.4 * fee**4])
        self.assertEqual(equity.trades.sum(), 4)

    def test_no_overlapping_compounding(self):
        data = ai.make_demo_data(400)
        for horizon in (1, 5, 20):
            result = ai.train_predictor(data, horizon)
            first = result.test_frame.index[0]
            result.frame["backtest_prediction"] = 0.1
            equity, stats = ai.simulate_portfolio(result, trade_cost_bps=5)
            expected = data.Close.iloc[-1] / result.frame.Open.iloc[first + 1] * 0.9995**2
            self.assertAlmostEqual(stats["buy_hold_return"], expected - 1)
            self.assertAlmostEqual(stats["strategy_return"], expected - 1)
            self.assertTrue((equity.signal_date < equity.date).all())
            self.assertEqual(equity.date.nunique(), len(result.frame) - first - 1)

    def test_initial_drawdown(self):
        self.assertAlmostEqual(ai.max_drawdown(pd.Series([0.8, 0.9, 1.1])), -0.2)

    def test_close_only_and_rsi_edges(self):
        data = ai.make_demo_data(200)[["Date", "Close"]]
        data["Close"] = np.arange(1, 201)
        result = ai.train_predictor(ai.normalize_market_frame(data, "test"))
        self.assertEqual(result.frame.rsi_14_scaled.iloc[-1], 1)
        self.assertEqual(ai.rsi(pd.Series([1.0] * 20), 14).iloc[-1], 50)
        with self.assertRaisesRegex(SystemExit, "Open"):
            ai.simulate_portfolio(result)

    def test_bad_inputs(self):
        data = ai.make_demo_data(200)
        for col, value in [("Close", 0), ("Volume", -1), ("Open", np.nan),
                           ("Date", data.Date.iloc[1])]:
            invalid = data.copy()
            invalid.loc[0, col] = value
            with self.assertRaises(SystemExit):
                ai.normalize_market_frame(invalid, "test")
        for cost in (np.nan, -1, 10_000):
            with self.assertRaises(ValueError):
                ai.backtest(data, pd.Series("BUY", index=data.index), cost)

    def test_ex_dividend_and_duplicate_event(self):
        frame = ai.make_demo_data(200)
        frame.loc[:, ["Open", "High", "Low", "Close"]] = 100.0
        frame.loc[120:, ["Open", "High", "Low", "Close"]] = 98.0
        events = pd.DataFrame({"Symbol": ["ETF"] * 2, "Date": [frame.Date.iloc[120]] * 2,
                               "Dividend": [2, 2]})
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "ETF.csv"
            frame.to_csv(path, index=False)
            adjusted = research.prepare(path, events)
            np.testing.assert_allclose(adjusted.Open, 100)
            np.testing.assert_allclose(adjusted.Close, 100)

    def test_html_handles_untrusted_label(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.html"
            model = ai.train_predictor(ai.make_demo_data(300))
            ai.save_html_report(model, "</script>demo", path, 1000, 5)
            page = path.read_text(encoding="utf-8")
            self.assertNotIn("</script>demo", page)
            report = json.loads(re.search(r"const report = (.*);", page).group(1))
            self.assertEqual(report["label"], "</script>demo")
            self.assertAlmostEqual(report["equity"][-1]["strategy_value"],
                                   report["portfolio"]["final_strategy_value"])

    def test_download_cli_and_ledger(self):
        prices = ai.make_demo_data(700).set_index("Date")
        prices.index = pd.bdate_range("2018-07-02", periods=len(prices), name="Date")
        prices.columns = pd.MultiIndex.from_product([prices.columns, ["ETF"]])
        with TemporaryDirectory() as tmp, patch.dict("sys.modules") as modules:
            provider = unittest.mock.Mock()
            provider.download.return_value = prices
            modules["yfinance"] = provider
            args = ["compare_strategies.py", "--tickers", "ETF", "--output", tmp,
                    "--split", "2020-09-01", "--end", "2021-02-01", "--ledger"]
            with patch("sys.argv", args), redirect_stdout(io.StringIO()):
                research.main()
            self.assertTrue(provider.download.call_args.kwargs["auto_adjust"])
            summary = pd.read_csv(Path(tmp) / "holdout.csv")
            ledger = pd.read_csv(Path(tmp) / "holdout_ledger.csv")
            self.assertTrue((ledger.signal_date < ledger.date).all())
            self.assertEqual(len(summary), 40)
            for row in summary.loc[summary.symbol == "ETF"].to_dict("records"):
                daily = ledger.loc[(ledger.strategy == row["strategy"])
                                   & (ledger.cost_bps == row["cost_bps"])]
                self.assertEqual(row["fills"], daily.trades.sum())
                self.assertAlmostEqual(row["return"], daily.strategy_multiplier.iloc[-1] - 1)

    def test_paired_bootstrap(self):
        wealth = np.cumprod(np.tile([1.01, 0.99, 1.02], 40))
        paths = [pd.DataFrame({"date": np.arange(len(wealth)), "strategy": name,
                               "symbol": "ETF", "cost_bps": 5, "strategy_multiplier": wealth})
                 for name in ("buy_hold", "rsi_dip")]
        result = risk_check.compare(pd.concat(paths), "rsi_dip", draws=100)
        for difference in result.values():
            np.testing.assert_allclose(difference, [0, 0])

    def test_cash_and_share_accounting(self):
        data = ai.make_demo_data(500)
        sessions, signals = research.strategies(data, data.Date.iloc[320], data.Date.iloc[-1])
        for name, orders in signals.items():
            value = ai.backtest(sessions, orders, 5).strategy_multiplier
            cash, shares = 1.0, 0.0
            wealth = []
            for row, order in zip(sessions.itertuples(), orders):
                if order == "BUY" and cash:
                    shares, cash = cash * 0.9995 / row.Open, 0.0
                elif order == "SELL" and shares:
                    cash, shares = shares * row.Open * 0.9995, 0.0
                wealth.append(cash + shares * row.Close)
            if shares:
                wealth[-1] *= 0.9995
            np.testing.assert_allclose(value, wealth, err_msg=name)

    def test_selection_requires_breadth(self):
        records = []
        for name, gains, score in [("buy_hold", 4, 4), ("concentrated", 2, 3),
                                   ("broad", 3, 2), ("other", 4, 1)]:
            for i, symbol in enumerate(["A", "B", "C", "D", "PORTFOLIO"]):
                records.append({"strategy": name, "symbol": symbol, "cost_bps": 5,
                                "return": 0.2 if i < gains or i == 4 else -0.1, "sharpe": score})
        self.assertEqual(research.select_candidate(pd.DataFrame(records)), "broad")


if __name__ == "__main__":
    unittest.main()
