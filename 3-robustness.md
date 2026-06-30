# Layer 3, building
on the funnel. Add two robustness checks that
# catch survivors that only worked by luck or
one magic setting.
PARAMETER SENSITIVITY: for each strategy family, group all its parameter configs and report the mean out-of-sample Sharpe, standard deviation of out-of-sample Sharpe across those configs,
and the fraction of configs with a positive out-of-sample Sharpe.
The logic: if a family only works on one exact setting and falls apart on the others, that is a red flag, it was probably curve fit.
A tight spread with
a high positive fraction means the edge is real
and not dependent on
one magic number.
BOOTSTRAP STRESS TEST: for each top survivor, take its out-of-sample daily returns and reshuffle the order a few hundred times (default 200). Each reshuffle gives a different equity path, so you get a distribution of outcomes instead the single one
that happened. Report the 5th, 50th, and 95th percentile Sharpe, and the worst-case drawdown across the reshuffles. The point: a survivor whose worst case is still survivable
one that looks great only in the exact order history happened to fall is fragile. Flag each survivor solid or fragile based on its worst-case drawdown, and write the results out they can be
charted later.