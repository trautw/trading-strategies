# Layer 4, a standalone check. In the main sweep,
momentum was
# tested on each asset by itself and
scored
near zero.
But the
# strongest documented form is cross-sectional, ranking assets
# against each other. Build that and
compare.
CROSS-SECTIONAL MOMENTUM: use the same asset universe and the same minimum-history filter as the main tester. Every 21 trading days (about monthly), rank all the assets by their trailing return.
Test a few lookbacks: 3 months, 6 months, and
12-months-minus-the-most-recent-month version (skipping the last month avoids short-term reversal). Go long the top third of ranked assets and short the bottom third, equal weight, and hold until the
rebalance. Apply the same realistic per-asset transaction
costs on the turnover.
VALIDATION: score it the same way as the main
tester, an
in-sample vs out-of-sample split plus a walk-forward out-of-sample
Sharpe and drawdown, so the number is directly comparable to the single-asset momentum from the sweep.
REPORT: the out-of-sample Sharpe at each lookback,
side by side
with the single-asset momentum result, and a plain statement of
whether ranking assets against each other beat trading momentum
on
each one alone. Report the drawdowns as they come out, they tend to
be deep, and note if the result leaned on one market regime. Write the results to a csv. Do not tune it to look good, report what happens.