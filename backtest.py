"""
Layer 2: Backtest engine, walk-forward validation, and six-filter survival funnel.

Builds on strategies.py. Importable by later layers.

CONVENTIONS
- Positions from `build_configs()` are already shifted by one bar (Layer 1) so
  position(t) was decided using data through t-1. The backtest therefore
  multiplies position(t) by the asset's same-day close-to-close return — this
  is mathematically equivalent to "signal × next-day return", which is the
  Layer 2 spec phrasing.
- Per-side transaction cost is charged on every position change. Default is
  1 bp; crypto tickers use 10 bp.
- Walk-forward: 5 sequential windows, 70%/30% IS/OOS within each window. The
  out-of-sample tails are stitched into one series; OOS Sharpe and OOS max
  drawdown are computed on that stitched series.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from strategies import UNIVERSE, build_configs, download_data


# =============================================================================
# Metrics
# =============================================================================

ANN_FACTOR = np.sqrt(252)


def sharpe(returns: pd.Series) -> float:
    if returns is None or len(returns) < 2:
        return 0.0
    sd = returns.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return 0.0
    return float(returns.mean() / sd * ANN_FACTOR)


def max_drawdown(returns: pd.Series) -> float:
    if returns is None or len(returns) == 0:
        return 0.0
    equity = (1 + returns.fillna(0)).cumprod()
    peak = equity.cummax()
    return float((equity / peak - 1).min())


def trade_count(pos: pd.Series) -> int:
    if pos is None or len(pos) == 0:
        return 0
    diff = pos.diff()
    diff.iloc[0] = pos.iloc[0]
    return int((diff != 0).sum())


# =============================================================================
# Backtest
# =============================================================================

CRYPTO_TICKERS = {"BTC-USD", "ETH-USD"}
DEFAULT_COST = 0.0001    # 1 bp per side
CRYPTO_COST = 0.0010     # 10 bp per side


def cost_for(ticker: str, default: float = DEFAULT_COST,
             crypto: float = CRYPTO_COST) -> float:
    return crypto if ticker in CRYPTO_TICKERS else default


def backtest_returns(pos: pd.Series, prices: pd.Series, cost: float = DEFAULT_COST) -> pd.Series:
    asset_ret = prices.pct_change().fillna(0.0)
    pos = pos.astype(float)
    strat_ret = pos * asset_ret
    trade_size = (pos - pos.shift(1).fillna(0.0)).abs()
    return strat_ret - trade_size * cost


# =============================================================================
# Walk-forward
# =============================================================================

def walk_forward(pos: pd.Series, prices: pd.Series, cost: float = DEFAULT_COST,
                 n_windows: int = 5, is_frac: float = 0.70) -> dict:
    n = len(prices)
    rets = backtest_returns(pos, prices, cost)
    is_parts: list[pd.Series] = []
    oos_parts: list[pd.Series] = []
    oos_pos_parts: list[pd.Series] = []

    base = n // n_windows
    for i in range(n_windows):
        start = i * base
        end = (i + 1) * base if i < n_windows - 1 else n
        is_end = start + int((end - start) * is_frac)
        is_parts.append(rets.iloc[start:is_end])
        oos_parts.append(rets.iloc[is_end:end])
        oos_pos_parts.append(pos.iloc[is_end:end])

    is_combined = pd.concat(is_parts)
    oos_combined = pd.concat(oos_parts)
    oos_trades = sum(trade_count(p) for p in oos_pos_parts)

    return {
        "is_sharpe": sharpe(is_combined),
        "oos_sharpe": sharpe(oos_combined),
        "oos_max_dd": max_drawdown(oos_combined),
        "oos_trades": oos_trades,
    }


# =============================================================================
# Sweep
# =============================================================================

def _family(fn) -> str:
    raw = fn.__name__
    return raw[2:] if raw.startswith("s_") else raw


def run_sweep(configs, data) -> pd.DataFrame:
    n_assets = len(data)
    n_configs = len(configs)
    total = n_assets * n_configs
    print(f"Running sweep: {n_configs} configs x {n_assets} assets = {total} backtests")
    rows = []
    for ticker in sorted(data):
        df = data[ticker]
        prices = df["close"]
        c = cost_for(ticker)
        for name, fn, params, cat in configs:
            try:
                pos = fn(df, **params)
                m = walk_forward(pos, prices, c)
            except Exception:
                m = {"is_sharpe": np.nan, "oos_sharpe": np.nan,
                     "oos_max_dd": np.nan, "oos_trades": 0}
            rows.append({
                "config": name,
                "asset": ticker,
                "category": cat,
                "family": _family(fn),
                **m,
            })
        print(f"  {ticker:<10} done ({len(rows)}/{total})")
    return pd.DataFrame(rows)


# =============================================================================
# Six-filter funnel
# =============================================================================

DEFAULT_THRESHOLDS = {
    "max_dd_min": -0.35,    # F1: OOS MDD better than -35%
    "oos_sharpe_min": 0.5,  # F2: OOS Sharpe > 0.5
    "oos_sharpe_max": 2.5,  # F3: OOS Sharpe < 2.5 (above = asset luck, not strategy)
    "oos_vs_is_max": 1.30,  # F4: OOS Sharpe not more than ~30% above IS
    "min_trades": 30,       # F5: at least 30 OOS trades
    # F6: in-sample Sharpe > 0 (no separate threshold)
}


def apply_filters(df: pd.DataFrame, t: dict | None = None) -> pd.DataFrame:
    t = t or DEFAULT_THRESHOLDS
    out = df.copy()
    out["f1_mdd"]        = out["oos_max_dd"] > t["max_dd_min"]
    out["f2_sharpe_min"] = out["oos_sharpe"] > t["oos_sharpe_min"]
    out["f3_sharpe_cap"] = out["oos_sharpe"] < t["oos_sharpe_max"]
    out["f4_oos_vs_is"]  = out["oos_sharpe"] <= out["is_sharpe"] * t["oos_vs_is_max"]
    out["f5_trades"]     = out["oos_trades"] >= t["min_trades"]
    out["f6_is_pos"]     = out["is_sharpe"] > 0
    out["survives"] = (out["f1_mdd"] & out["f2_sharpe_min"] & out["f3_sharpe_cap"]
                       & out["f4_oos_vs_is"] & out["f5_trades"] & out["f6_is_pos"])
    return out


def funnel_report(sweep: pd.DataFrame, t: dict | None = None, top_n: int = 20) -> pd.DataFrame:
    t = t or DEFAULT_THRESHOLDS
    df = apply_filters(sweep, t)
    n = len(df)
    pos = int((df["oos_sharpe"] > 0).sum())
    cleared = int((df["oos_sharpe"] > t["oos_sharpe_min"]).sum())
    survived = int(df["survives"].sum())

    print()
    print("=" * 64)
    print("FUNNEL")
    print("=" * 64)
    print(f"  Total backtests:        {n}")
    print(f"  Positive OOS Sharpe:    {pos:>5}  ({100*pos/max(n,1):5.1f}%)")
    print(f"  Cleared OOS Sharpe>0.5: {cleared:>5}  ({100*cleared/max(n,1):5.1f}%)")
    print(f"  Survived all 6 filters: {survived:>5}  ({100*survived/max(n,1):5.1f}%)")
    print()

    print("--- Survival by category ---")
    by_cat = df.groupby("category").agg(
        total=("survives", "size"),
        survivors=("survives", "sum"),
        mean_oos_sharpe=("oos_sharpe", "mean"),
    )
    by_cat["survival_pct"] = (100 * by_cat["survivors"] / by_cat["total"]).round(1)
    print(by_cat.sort_values("survivors", ascending=False).to_string())
    print()

    print("--- Survival by family ---")
    by_fam = df.groupby("family").agg(
        total=("survives", "size"),
        survivors=("survives", "sum"),
        mean_oos_sharpe=("oos_sharpe", "mean"),
    )
    by_fam["survival_pct"] = (100 * by_fam["survivors"] / by_fam["total"]).round(1)
    print(by_fam.sort_values(["survivors", "mean_oos_sharpe"], ascending=False).to_string())
    print()

    cols = ["config", "asset", "category", "is_sharpe", "oos_sharpe",
            "oos_max_dd", "oos_trades"]
    top = (df[df["survives"]]
           .sort_values("oos_sharpe", ascending=False)
           .head(top_n)[cols])
    print(f"--- Top {top_n} survivors by OOS Sharpe ---")
    if len(top) == 0:
        print("  (no survivors)")
    else:
        print(top.to_string(index=False, float_format=lambda v: f"{v: .3f}"))
    return df


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    out_dir = Path(__file__).parent

    data = download_data()
    print(f"Loaded {len(data)} assets.")
    configs = build_configs()
    print(f"Loaded {len(configs)} configs.")

    sweep = run_sweep(configs, data)
    sweep_path = out_dir / "sweep_results.csv"
    sweep.to_csv(sweep_path, index=False)
    print(f"\nTotal backtests run: {len(sweep)}")
    print(f"Wrote sweep -> {sweep_path}")

    annotated = funnel_report(sweep)
    annotated.to_csv(out_dir / "sweep_results_filtered.csv", index=False)
