# Strategy audit · December 16, 2026

**The RSI dip strategy gained 25.45% after simulated costs in the final test. Buying and holding the same ETFs gained 43.10%.** RSI limited the largest portfolio decline to 6.34%, compared with 20.21% for buy-and-hold. This is a candidate for paper testing when smaller drawdowns matter. No active portfolio beat buy-and-hold on total return in the final window.

## What changed

The [original snapshot](https://github.com/Israelhdz4/ai_predictor/tree/97dc82cdba9c3daa8a01f9b943d9b33eb1c68d86) contained one ridge trading rule, a passive benchmark, README, dependencies, ignore rules and five sample data/output files. BUY, HOLD and SELL were actions within that one strategy. There was no test suite.

| Original issue | Effect and correction |
| --- | --- |
| The feature builder removed rows missing future labels. | The latest forecast reused inputs from at least one horizon ago. Retain the unlabeled tail and refit separately for the latest close. |
| The chronological split included labels reaching the test window. | Future prices could influence training for multi-day forecasts. Require each label date to precede the first decision in its block. |
| The simulator traded on the signal close and compounded every overlapping N-day target. | A five-day label could count a price move five times. Fill at the following open, credit overnight changes to the prior position and mark each session once. |
| The benchmark paid no costs, open positions escaped exit costs and initial losses could disappear from drawdown. | Apply identical friction to entries and exits on both sides of the comparison, liquidate at the final close and include initial capital in drawdown. |
| Missing volume, zero daily ranges and periods without declines yielded undefined features. | Use neutral missing-data defaults and handle flat/rising RSI explicitly. Require actual opens for simulation. Validate dates, prices and costs. |
| The confidence heuristic appeared as a percentage. | Label it as a heuristic. The direction baseline is the test majority in hindsight. Neither is a probability of profitable trading. |

I reproduced both original prediction CSVs numerically. The saved sample report showed +8.26% at 2 basis points per side and the demo showed −9.58% at 1 basis point. Both were generated series. At 5 basis points the original simulator produced +8.09% and −10.16%. The regenerated examples with corrected accounting produced +11.51% and −8.69%. These examples only check the software.

I also ran the untouched implementation on unadjusted ETF bars from July 2018, using its default 25% split and 5 basis points. Its test started November 18, 2024. DIA returned −9.22%, IWM +18.11%, QQQ +13.35% and SPY +4.95%. The dates, adjustments and execution conventions differ from the controlled comparison below.

## Controlled comparison

I used Alpaca SIP daily bars and cash distribution events for DIA, IWM, QQQ and SPY. The source covered January 4, 2016 through December 15, 2026, with 2,754 bars per instrument. I used history from July 2018 because earlier distribution records appeared incomplete. One exact duplicate QQQ dividend on September 19, 2022 was removed. For each ex-date the OHLC series is multiplied from that date onward by the preceding close divided by that close less the distribution. This approximates dividend reinvestment. There were no reported splits in this set. Raw market files are excluded. [Input hashes](results/inputs.sha256) identify the snapshot. A different provider may give different results.

The validation window ran from January 2, 2020 through December 29, 2023 (1,006 sessions). I selected the active rule with the highest annualized Sharpe ratio at 5 basis points among profitable portfolios with gains on at least three ETFs. Only then did I evaluate January 2, 2024 through December 15, 2026 (742 sessions). I kept the parameters fixed. The other final-window results are comparisons, not a second selection round.

Each period starts with 25% allocated to each instrument, with no transfers between them. All rules use long or cash positions, fractional shares, zero interest on cash, no leverage and no taxes. A fill costs 0.05% of traded value including assumed slippage. The stress test charges 0.10%. Drawdowns use daily closing wealth. Sharpe uses the sample standard deviation of daily portfolio returns, a zero risk-free rate and 252 sessions per year. Exposure is the mean fraction of sessions invested per instrument.

| Rule | Validation net | Final net | Final worst drawdown | Final Sharpe | Fills | Final net at 0.10% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| buy_hold | 55.25% | 43.10% | -20.21% | 0.79 | 8 | 42.96% |
| sma200 | 35.54% | 32.87% | -11.26% | 0.80 | 60 | 31.91% |
| buffered200 | 41.26% | 33.99% | -10.83% | 0.82 | 24 | 33.59% |
| cross50_200 | 30.69% | 27.52% | -16.80% | 0.61 | 16 | 27.26% |
| momentum252 | 33.05% | 30.50% | -21.65% | 0.66 | 34 | 29.97% |
| rsi_dip | 22.50% | 25.45% | -6.34% | 1.09 | 628 | 15.97% |
| ridge_fixed | 55.28% | 29.23% | -16.42% | 0.76 | 394 | 22.99% |
| ridge_walk_1 | -5.76% | 24.38% | -16.97% | 0.64 | 352 | 18.98% |
| ridge_walk_5 | 4.68% | 14.37% | -16.55% | 0.40 | 262 | 10.71% |
| ridge_walk_20 | 2.68% | 30.38% | -17.13% | 0.66 | 182 | 27.48% |

### Rules and interpretation

- **rsi_dip** uses two-session RSI from simple rolling gains and losses. Enter when RSI is below 10 and the close is above its 200-session simple average. Exit when RSI exceeds 70 or the close falls to or below that average. Otherwise hold the prior position. Signals use the close and fill at the next open.
- **sma200** holds above the 200-session average. **buffered200** enters above 102% of that average and exits below 98%. **cross50_200** holds when the 50-session average exceeds the 200-session average. **momentum252** holds when the close exceeds its level 252 sessions earlier.
- **ridge_fixed** uses the original one-day ridge rule with corrected timing and one fit per evaluation window. **ridge_walk** variants refit every 21 sessions on all mature data, forecasting 1, 5 or 20 sessions. All use alpha 8 and ±0.2% thresholds.

The selected rule earned 8.00% annualized, with exposure averaging 31.67% in the final period. All four ETF allocations gained at 5 basis points, from +16.22% for DIA to +34.31% for IWM. Only IWM beat its own passive return. The rule closed 314 round trips, 67.20% profitable. Its worst single trade lost 8.39%. I cross-checked all daily portfolio paths with an independent cash-and-shares calculation and independently recomputed the RSI decisions.

| RSI net returns | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 to Dec 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| At 0.05% per fill | +5.49% | +20.58% | −3.19% | −0.52% | +9.51% | +7.22% | +6.84% |

The RSI validation Sharpe of 0.748 barely exceeded fixed ridge at 0.735 and the buffered average at 0.733. Doubling costs cut the RSI final Sharpe from 1.09 to 0.73, below passive at 0.79. Without dividend adjustments the RSI final return was 25.44% versus passive at 38.94%.

A paired moving-block bootstrap of the final daily portfolio returns gave a 95% percentile interval of −0.76 to +1.23 for RSI Sharpe minus passive Sharpe (5,000 draws, 21-session blocks, seed 42). The interval includes zero. This diagnostic resamples existing returns and does not rerun model selection. The four ETFs share US equity risk and one historical holdout offers limited evidence.

## Highest-value next steps

1. **Measure fills in a paper account before considering deployment.** Log each decision timestamp, quoted spread, simulated open, actual paper fill and slippage. The 628 fills made a five-basis-point change worth 9.48 percentage points of cumulative return.
2. **Test a lower-turnover control on fresh dates.** The buffered average earned 33.99% with 24 fills and a 10.83% drawdown. Compare it prospectively with RSI, buy-and-hold and a fixed stock/cash mix. Include a realistic cash yield given RSI's time out of the market.
3. **Validate outside this single market regime.** Freeze the rules before testing earlier crises or other asset classes with verified corporate actions. Record every attempted rule. Additional parameter searches on this holdout will weaken its evidentiary value.

[Validation results](results/validation.csv) · [Final results](results/holdout.csv) · [Validation by year](results/validation_annual.csv) · [Final by year](results/holdout_annual.csv) · [Rerun instructions](README.md)
