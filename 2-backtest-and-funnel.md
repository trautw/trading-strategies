# Layer 2, building
on Layer 1. Add the backtest engine, the
# walk-forward validation, and the six-filter
survival funnel.
BACKTEST: a strategy's daily return is its position times the asset's next-day return, minus a per-side transaction cost (default 1bp, configurable, and you can set it higher for crypto).
Compute three metrics on any return series: annualized Sharpe (mean/std times sqrt(252)), max drawdown, and trade count (number of times the position changes).
WALK-FORWARD (this is the important part): split
history into 5 sequential windows. Within each window, the first 70% is in-sample and the last 30% is out-of-sample. Run the strategy and keep ONLY the out-of-sample tail of each window. all 5 out-of-sample tails into one combined
Sharpe and max drawdown on that stitched out-of-sample series. That combined out-of-sample number is the one that matters, because the strategy was never tuned on it.

# The sweep,
the filters, and the funnel report.
SWEEP: run every (config x asset) combination. For each one record: in-sample Sharpe,
out-of-sample
Sharpe
(from the stitched
walk-forward series), out-of-sample max drawdown,
and trade count.
Write it all to sweep_results. csv and print the
total backtest
count.
SIX FILTERS (applied
to the out-of-sample results, all the
thresholds configurable). A strategy survives only if it passes ALL of these:
1. out-of-sample max
drawdown better than
- 35%
2. out-of-sample Sharpe
3. out-of-sample Sharpe below 2.5 (above that = too
good, the
asset did the work, not the strategy)
4. out-of-sample Sharpe not more than ~30%
above in-sample
(a big gap is the overfit signature)
5. at least 30 trades (so the result is statistically meaningful)
6. in-sample Sharpe positive
FUNNEL REPORT: print the attrition, total backtests, then how many had positive out-of-sample,
how many cleared
0.5, how many
survived all six. Then survival rate by category and by family with
mean out-of-sample Sharpe,
and a top-survivors
table. This funnel
is the centerpiece.