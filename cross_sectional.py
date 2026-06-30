"""
Layer 4: Cross-sectional momentum.

Same universe and minimum-history filter as the main tester. Every 21 trading
days, rank assets by trailing return and go long the top tercile / short the
bottom tercile, equal weight, hold until rebalance. Per-asset transaction
costs (10 bp crypto, 1 bp everything else) charged on turnover.

Validated with the same 5-window 70/30 IS/OOS walk-forward as Layer 2, so the
OOS Sharpe is directly comparable to single-asset momentum results in
`sweep_results.csv`.

Three lookbacks tested verbatim — no tuning:
    3m            =  63 trading days
    6m            = 126 trading days
    12m_skip1m    = 252 trading days but skipping the most recent 21 days
                    (the standard "12-1" version that avoids short-term reversal)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from strategies import download_data
from backtest import cost_for, sharpe, max_drawdown


OUT_DIR = Path(__file__).parent
HOLD_BARS = 21

LOOKBACKS = [
    ("3m",         63,  0),
    ("6m",         126, 0),
    ("12m_skip1m", 252, 21),
]


# =============================================================================
# Cross-sectional weight construction
# =============================================================================

def _aligned_closes(data: dict) -> pd.DataFrame:
    """Stack closes on a single (US business day) calendar — SPY's index — so
    weekend-only crypto bars don't create days where only crypto can rank."""
    canonical_idx = data["SPY"].index
    return pd.DataFrame(
        {t: df["close"].reindex(canonical_idx) for t, df in data.items()}
    )


def cross_sectional_momentum(data: dict, lookback_bars: int, skip_last: int = 0,
                             hold: int = HOLD_BARS):
    """Returns (weights DataFrame, aligned closes DataFrame).

    weights(t) = decision made AT t (not yet shifted to held-during-t).
    The portfolio_returns() function applies the 1-bar shift.
    """
    closes = _aligned_closes(data)

    if skip_last > 0:
        trailing = closes.shift(skip_last) / closes.shift(skip_last + lookback_bars) - 1
    else:
        trailing = closes / closes.shift(lookback_bars) - 1

    n_dates = len(closes)
    weights = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    current = pd.Series(0.0, index=closes.columns)

    first_pos = None
    for pos in range(n_dates):
        if trailing.iloc[pos].dropna().size >= 6:
            first_pos = pos
            break
    if first_pos is None:
        return weights, closes

    for pos in range(first_pos, n_dates):
        if (pos - first_pos) % hold == 0:
            r = trailing.iloc[pos].dropna()
            if len(r) >= 6:
                n_third = max(1, len(r) // 3)
                top = r.nlargest(n_third).index
                bot = r.nsmallest(n_third).index
                current = pd.Series(0.0, index=closes.columns)
                current.loc[top] = 1.0 / n_third
                current.loc[bot] = -1.0 / n_third
        weights.iloc[pos] = current.values
    return weights, closes


def portfolio_returns(weights: pd.DataFrame, closes: pd.DataFrame) -> pd.Series:
    daily_ret = closes.pct_change().fillna(0.0)
    held = weights.shift(1).fillna(0.0)
    gross = (held * daily_ret).sum(axis=1)
    turnover = (weights - weights.shift(1).fillna(0.0)).abs()
    cost_vec = pd.Series({t: cost_for(t) for t in weights.columns})
    cost = (turnover * cost_vec).sum(axis=1)
    return gross - cost


# =============================================================================
# Walk-forward on a pre-computed return series (no per-asset position needed)
# =============================================================================

def walk_forward_on_returns(rets: pd.Series, n_windows: int = 5, is_frac: float = 0.70) -> dict:
    n = len(rets)
    is_parts, oos_parts = [], []
    base = n // n_windows
    for i in range(n_windows):
        start = i * base
        end = (i + 1) * base if i < n_windows - 1 else n
        is_end = start + int((end - start) * is_frac)
        is_parts.append(rets.iloc[start:is_end])
        oos_parts.append(rets.iloc[is_end:end])
    return {
        "is_sharpe": sharpe(pd.concat(is_parts)),
        "oos_sharpe": sharpe(pd.concat(oos_parts)),
        "oos_max_dd": max_drawdown(pd.concat(oos_parts)),
        "oos_returns": pd.concat(oos_parts),
    }


def regime_check(oos: pd.Series) -> dict:
    """Split stitched OOS in halves to check whether the result leaned on one regime."""
    half = len(oos) // 2
    return {
        "oos_h1_sharpe": sharpe(oos.iloc[:half]),
        "oos_h2_sharpe": sharpe(oos.iloc[half:]),
        "oos_h1_mdd": max_drawdown(oos.iloc[:half]),
        "oos_h2_mdd": max_drawdown(oos.iloc[half:]),
    }


# =============================================================================
# Run all lookbacks
# =============================================================================

def run_cross_sectional(data: dict) -> pd.DataFrame:
    rows = []
    for name, lb, skip in LOOKBACKS:
        w, closes = cross_sectional_momentum(data, lookback_bars=lb, skip_last=skip)
        rets = portfolio_returns(w, closes)
        first_active = (w.abs().sum(axis=1) > 0).idxmax()
        rets = rets.loc[first_active:]
        wf = walk_forward_on_returns(rets)
        reg = regime_check(wf["oos_returns"])
        turnover = (w - w.shift(1).fillna(0.0)).abs().sum(axis=1)
        n_rebalances = int((turnover > 0).sum())
        rows.append({
            "lookback": name,
            "lookback_bars": lb,
            "skip_last": skip,
            "is_sharpe": wf["is_sharpe"],
            "oos_sharpe": wf["oos_sharpe"],
            "oos_max_dd": wf["oos_max_dd"],
            "oos_h1_sharpe": reg["oos_h1_sharpe"],
            "oos_h2_sharpe": reg["oos_h2_sharpe"],
            "oos_h1_mdd": reg["oos_h1_mdd"],
            "oos_h2_mdd": reg["oos_h2_mdd"],
            "n_rebalances": n_rebalances,
        })
    return pd.DataFrame(rows)


# =============================================================================
# Single-asset comparison (from the main sweep)
# =============================================================================

SINGLE_ASSET_MAP = {
    "3m":         "ts_mom_60",   # 60-day  ≈ 3 months
    "6m":         "ts_mom_120",  # 120-day ≈ 6 months
    "12m_skip1m": "ts_mom_252",  # 252-day ≈ 12 months (no skip in single-asset version)
}


def single_asset_comparison(sweep_path: Path) -> pd.DataFrame:
    sweep = pd.read_csv(sweep_path)
    ts = sweep[sweep["family"] == "ts_momentum"].copy()
    rows = []
    for xs_name, cfg_name in SINGLE_ASSET_MAP.items():
        sub = ts[ts["config"] == cfg_name]
        rows.append({
            "lookback": xs_name,
            "single_asset_config": cfg_name,
            "single_asset_mean_oos_sharpe": float(sub["oos_sharpe"].mean()),
            "single_asset_median_oos_sharpe": float(sub["oos_sharpe"].median()),
            "single_asset_n_assets": int(len(sub)),
        })
    return pd.DataFrame(rows)


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    data = download_data()
    print(f"Universe: {len(data)} assets (same as main tester)")

    xs = run_cross_sectional(data)
    sa = single_asset_comparison(OUT_DIR / "sweep_results.csv")
    merged = xs.merge(sa, on="lookback")
    merged["winner"] = np.where(
        merged["oos_sharpe"] > merged["single_asset_mean_oos_sharpe"],
        "cross-sectional", "single-asset",
    )
    out_path = OUT_DIR / "cross_sectional_results.csv"
    merged.to_csv(out_path, index=False)

    print()
    print("=" * 96)
    print("CROSS-SECTIONAL MOMENTUM vs SINGLE-ASSET MOMENTUM   (OOS via walk-forward)")
    print("=" * 96)
    print(merged.to_string(index=False, float_format=lambda v: f"{v: .3f}"))
    print()

    print("Verdict (cross-sectional vs single-asset mean OOS Sharpe):")
    for _, r in merged.iterrows():
        diff = r["oos_sharpe"] - r["single_asset_mean_oos_sharpe"]
        verdict = "BEATS" if diff > 0 else "LOSES TO"
        print(f"  {r['lookback']:<12} xs {r['oos_sharpe']:+.3f}  vs  "
              f"single-asset mean {r['single_asset_mean_oos_sharpe']:+.3f}   "
              f"-> {verdict} single-asset ({diff:+.3f})")

    print()
    print("Regime check (OOS Sharpe per half + max drawdown per half):")
    for _, r in merged.iterrows():
        gap = r["oos_h2_sharpe"] - r["oos_h1_sharpe"]
        note = "  <-- leans on one half" if abs(gap) > 0.5 else ""
        print(f"  {r['lookback']:<12} h1 sh {r['oos_h1_sharpe']:+.3f}  "
              f"h2 sh {r['oos_h2_sharpe']:+.3f}   "
              f"h1 dd {r['oos_h1_mdd']:+.3f}  h2 dd {r['oos_h2_mdd']:+.3f}"
              f"{note}")

    print(f"\nWrote {out_path}")
