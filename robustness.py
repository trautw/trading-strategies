"""
Layer 3: Robustness checks on top of the funnel.

PARAMETER SENSITIVITY
    For each strategy family, aggregate its parameter configs (averaged across
    assets first, then aggregated across configs) and report mean / std of OOS
    Sharpe and the fraction of configs with positive OOS Sharpe. A family that
    only works on one exact setting and falls apart on the others looks like
    curve fitting; a tight spread with a high positive fraction is the signal
    that the edge isn't dependent on one magic number.

BOOTSTRAP STRESS TEST
    For each top survivor, resample its OOS daily returns `n_resh` times
    (default 200) and recompute Sharpe + max drawdown on each draw. Report
    5/50/95-percentile Sharpe and worst-case drawdown.

    Note: we resample WITH REPLACEMENT (a proper non-parametric bootstrap), not
    a pure permutation. A permutation only changes the order of returns, so
    the Sharpe ratio (a function of mean and std) is permutation-invariant —
    you'd get the same Sharpe every draw. Bootstrap resampling perturbs both
    the realized path (so MDD varies) and the sample of return values (so
    Sharpe varies), which is what the spec's "distribution of outcomes /
    p5, p50, p95 Sharpe" actually requires.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from strategies import build_configs, download_data
from backtest import (
    DEFAULT_THRESHOLDS,
    apply_filters,
    backtest_returns,
    cost_for,
    run_sweep,
)

OUT_DIR = Path(__file__).parent
FRAGILE_DD = -0.50  # bootstrap worst-case DD threshold for solid / fragile


# =============================================================================
# Helper: stitched OOS daily returns
# =============================================================================

def oos_returns(pos: pd.Series, prices: pd.Series, cost: float,
                n_windows: int = 5, is_frac: float = 0.70) -> pd.Series:
    """Same split as walk_forward(), but returns the stitched OOS daily return
    series (after transaction costs) rather than summary metrics."""
    n = len(prices)
    rets = backtest_returns(pos, prices, cost)
    parts = []
    base = n // n_windows
    for i in range(n_windows):
        start = i * base
        end = (i + 1) * base if i < n_windows - 1 else n
        is_end = start + int((end - start) * is_frac)
        parts.append(rets.iloc[is_end:end])
    return pd.concat(parts)


# =============================================================================
# Parameter sensitivity
# =============================================================================

def parameter_sensitivity(sweep: pd.DataFrame) -> pd.DataFrame:
    """Family-level statistics across the parameter grid.

    Step 1: collapse each config to one number by averaging OOS Sharpe across
    all assets it was tested on.
    Step 2: per family, compute mean/std/positive-fraction over its configs.
    """
    per_config = (sweep
                  .groupby(["family", "config"], as_index=False)["oos_sharpe"]
                  .mean())
    g = per_config.groupby("family")["oos_sharpe"]
    out = pd.DataFrame({
        "n_configs": g.size(),
        "mean_oos_sharpe": g.mean(),
        "std_oos_sharpe": g.std(ddof=0),
        "frac_positive": g.apply(lambda x: (x > 0).mean()),
    })
    return out.sort_values("mean_oos_sharpe", ascending=False)


# =============================================================================
# Bootstrap stress
# =============================================================================

def _bootstrap_sharpe_dd(arr: np.ndarray, n_resh: int, seed: int):
    rng = np.random.default_rng(seed)
    n = len(arr)
    sharpes = np.empty(n_resh)
    mdds = np.empty(n_resh)
    ann = np.sqrt(252)
    for i in range(n_resh):
        sample = rng.choice(arr, size=n, replace=True)
        sd = sample.std(ddof=0)
        sharpes[i] = (sample.mean() / sd * ann) if sd > 0 else 0.0
        equity = np.cumprod(1 + sample)
        peak = np.maximum.accumulate(equity)
        mdds[i] = (equity / peak - 1).min()
    return sharpes, mdds


def bootstrap_stress(rets: pd.Series, n_resh: int = 200, seed: int = 42):
    arr = rets.dropna().to_numpy()
    if len(arr) < 30:
        return None
    sharpes, mdds = _bootstrap_sharpe_dd(arr, n_resh, seed)
    return {
        "sharpe_p05": float(np.percentile(sharpes, 5)),
        "sharpe_p50": float(np.percentile(sharpes, 50)),
        "sharpe_p95": float(np.percentile(sharpes, 95)),
        "worst_case_dd": float(mdds.min()),
    }


def stress_survivors(sweep: pd.DataFrame, data: dict, config_lookup: dict,
                     n_resh: int = 200, fragile_threshold: float = FRAGILE_DD,
                     thresholds: dict | None = None) -> pd.DataFrame:
    annotated = apply_filters(sweep, thresholds)
    survivors = annotated[annotated["survives"]].copy()
    rows = []
    for _, r in survivors.iterrows():
        name = r["config"]
        asset = r["asset"]
        if name not in config_lookup or asset not in data:
            continue
        fn, params, cat = config_lookup[name]
        df = data[asset]
        pos = fn(df, **params)
        rets = oos_returns(pos, df["close"], cost_for(asset))
        bs = bootstrap_stress(rets, n_resh=n_resh)
        if bs is None:
            continue
        rows.append({
            "config": name,
            "asset": asset,
            "category": cat,
            "observed_oos_sharpe": float(r["oos_sharpe"]),
            "observed_oos_max_dd": float(r["oos_max_dd"]),
            **bs,
            "flag": "solid" if bs["worst_case_dd"] > fragile_threshold else "fragile",
        })
    return (pd.DataFrame(rows)
            .sort_values("observed_oos_sharpe", ascending=False)
            .reset_index(drop=True))


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    data = download_data()
    configs = build_configs()
    config_lookup = {name: (fn, params, cat) for name, fn, params, cat in configs}

    sweep_path = OUT_DIR / "sweep_results.csv"
    if sweep_path.exists():
        sweep = pd.read_csv(sweep_path)
        print(f"Loaded cached sweep: {sweep_path} ({len(sweep)} rows)")
    else:
        sweep = run_sweep(configs, data)
        sweep.to_csv(sweep_path, index=False)
        print(f"Ran fresh sweep -> {sweep_path}")

    # 1. Parameter sensitivity
    ps = parameter_sensitivity(sweep)
    ps_path = OUT_DIR / "param_sensitivity.csv"
    ps.to_csv(ps_path)
    print()
    print("=" * 72)
    print("PARAMETER SENSITIVITY (per family, across its parameter configs)")
    print("=" * 72)
    print(ps.to_string(float_format=lambda v: f"{v: .3f}"))
    print(f"\n  -> {ps_path}")

    # 2. Bootstrap stress test for survivors
    bs = stress_survivors(sweep, data, config_lookup, n_resh=200)
    bs_path = OUT_DIR / "bootstrap_results.csv"
    bs.to_csv(bs_path, index=False)
    print()
    print("=" * 72)
    print(f"BOOTSTRAP STRESS TEST (200 resamples w/ replacement, "
          f"fragile if worst-DD < {FRAGILE_DD:.0%})")
    print("=" * 72)
    if len(bs) == 0:
        print("  (no survivors to bootstrap)")
    else:
        print(bs.to_string(index=False, float_format=lambda v: f"{v: .3f}"))
        solid = int((bs["flag"] == "solid").sum())
        fragile = int((bs["flag"] == "fragile").sum())
        print(f"\n  SOLID:   {solid}")
        print(f"  FRAGILE: {fragile}")
        print(f"  -> {bs_path}")
