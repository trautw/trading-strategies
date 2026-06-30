"""
Layer 1: Data + Strategy library.

DATA: `download_data()` pulls daily OHLCV from yfinance (auto_adjust=True) for a
fixed universe of index ETFs, sector ETFs, crypto, and large caps. Assets with
fewer than MIN_BARS bars of history are dropped.

STRATEGY LIBRARY: each strategy is `f(df, **params) -> pd.Series` returning a
discrete position in {-1, 0, +1} (long / flat / short). Positions returned by
`build_configs()` are **shifted by one bar** so today's position only uses data
up to yesterday — no look-ahead. `df` is expected to have columns: open, high,
low, close, volume.

`build_configs()` returns a list of tuples:
    (name: str, fn: Callable, params: dict, category: str)

Run this module directly to download data and print the config count.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# Data layer
# =============================================================================

UNIVERSE = [
    # Index ETFs
    "SPY", "QQQ", "IWM", "DIA",
    # Sector ETFs
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLU", "XLY",
    # Crypto
    "BTC-USD", "ETH-USD",
    # Large caps
    "AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "META", "JPM",
]
MIN_BARS = 500
DATA_DIR = Path(__file__).parent / "data"


def download_data(tickers=UNIVERSE, start: str = "2010-01-01", end: str | None = None,
                  cache: bool = True) -> dict[str, pd.DataFrame]:
    """Download daily OHLCV from yfinance with auto_adjust=True.

    Drops any asset with fewer than MIN_BARS bars. Caches per-ticker parquet
    files under DATA_DIR so re-runs don't re-download.

    Returns a dict {ticker: DataFrame} with lower-case columns
    open / high / low / close / volume.
    """
    import yfinance as yf

    DATA_DIR.mkdir(exist_ok=True)
    out: dict[str, pd.DataFrame] = {}

    def _cache_path(t: str) -> Path:
        return DATA_DIR / f"{t.replace('-', '_')}.csv"

    to_fetch = []
    for t in tickers:
        cp = _cache_path(t)
        if cache and cp.exists():
            df = pd.read_csv(cp, index_col=0, parse_dates=True)
            out[t] = df
        else:
            to_fetch.append(t)

    if to_fetch:
        raw = yf.download(to_fetch, start=start, end=end, auto_adjust=True,
                          progress=False, group_by="ticker", threads=True)
        for t in to_fetch:
            try:
                df = raw.copy() if len(to_fetch) == 1 else raw[t].copy()
            except KeyError:
                continue
            df.columns = [c.lower() for c in df.columns]
            keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
            df = df[keep].dropna()
            if df.empty:
                continue
            if cache:
                df.to_csv(_cache_path(t))
            out[t] = df

    # Min-bars filter
    filtered = {t: df for t, df in out.items() if len(df) >= MIN_BARS}
    dropped = sorted(set(out) - set(filtered))
    if dropped:
        print(f"Dropped (< {MIN_BARS} bars): {dropped}")
    return filtered


# =============================================================================
# Signal finalizer (no look-ahead, discrete {-1, 0, +1})
# =============================================================================

def _finalize(pos: pd.Series) -> pd.Series:
    """Clip to {-1, 0, +1} and shift by one bar so today's position uses only
    data up to yesterday."""
    discrete = pos.fillna(0).clip(-1, 1).round()
    return discrete.shift(1).fillna(0).astype(int)


def _wrap(fn):
    """Wrap a raw strategy function so its output is finalized."""
    def wrapped(df, **kw):
        return _finalize(fn(df, **kw))
    wrapped.__name__ = fn.__name__
    wrapped.__wrapped__ = fn
    return wrapped


# =============================================================================
# Indicator helpers
# =============================================================================

def _sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def _wma(s: pd.Series, n: int) -> pd.Series:
    w = np.arange(1, n + 1, dtype=float)
    return s.rolling(n, min_periods=n).apply(lambda x: np.dot(x, w) / w.sum(), raw=True)


def _hull(s: pd.Series, n: int) -> pd.Series:
    half = max(1, n // 2)
    sqrt_n = max(1, int(round(np.sqrt(n))))
    return _wma(2 * _wma(s, half) - _wma(s, n), sqrt_n)


def _rsi(s: pd.Series, n: int = 14) -> pd.Series:
    diff = s.diff()
    up = diff.clip(lower=0.0)
    dn = (-diff).clip(lower=0.0)
    roll_up = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    roll_dn = dn.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = roll_up / roll_dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _true_range(df: pd.DataFrame) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    return pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return _true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def _bollinger(s: pd.Series, n: int, k: float):
    m = _sma(s, n)
    sd = s.rolling(n, min_periods=n).std(ddof=0)
    return m, m + k * sd, m - k * sd, sd


def _zscore(s: pd.Series, n: int) -> pd.Series:
    m = s.rolling(n, min_periods=n).mean()
    sd = s.rolling(n, min_periods=n).std(ddof=0)
    return (s - m) / sd.replace(0, np.nan)


def _macd(s: pd.Series, fast: int, slow: int, signal: int):
    macd_line = _ema(s, fast) - _ema(s, slow)
    sig = _ema(macd_line, signal)
    return macd_line, sig, macd_line - sig


def _adx(df: pd.DataFrame, n: int = 14):
    h, l = df["high"], df["low"]
    up = h.diff()
    dn = -l.diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = _true_range(df)
    atr = tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return adx, plus_di, minus_di


def _stoch(df: pd.DataFrame, n: int, d: int = 3):
    hh = df["high"].rolling(n, min_periods=n).max()
    ll = df["low"].rolling(n, min_periods=n).min()
    k = 100 * (df["close"] - ll) / (hh - ll).replace(0, np.nan)
    return k, k.rolling(d, min_periods=d).mean()


def _cci(df: pd.DataFrame, n: int) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    m = tp.rolling(n, min_periods=n).mean()
    md = (tp - m).abs().rolling(n, min_periods=n).mean()
    return (tp - m) / (0.015 * md.replace(0, np.nan))


def _williams_r(df: pd.DataFrame, n: int) -> pd.Series:
    hh = df["high"].rolling(n, min_periods=n).max()
    ll = df["low"].rolling(n, min_periods=n).min()
    return -100 * (hh - df["close"]) / (hh - ll).replace(0, np.nan)


def _keltner(df: pd.DataFrame, n: int, k: float):
    mid = _ema(df["close"], n)
    a = _atr(df, n)
    return mid, mid + k * a, mid - k * a


def _vwap_rolling(df: pd.DataFrame, n: int) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    pv = tp * df["volume"]
    return pv.rolling(n, min_periods=n).sum() / df["volume"].rolling(n, min_periods=n).sum()


def _obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["close"].diff().fillna(0.0))
    return (direction * df["volume"]).cumsum()


def _cmf(df: pd.DataFrame, n: int) -> pd.Series:
    h, l, c, v = df["high"], df["low"], df["close"], df["volume"]
    mfm = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    mfv = mfm * v
    return mfv.rolling(n, min_periods=n).sum() / v.rolling(n, min_periods=n).sum()


def _mfi(df: pd.DataFrame, n: int) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    rmf = tp * df["volume"]
    direction = np.sign(tp.diff().fillna(0.0))
    pos_mf = (rmf * (direction > 0)).rolling(n, min_periods=n).sum()
    neg_mf = (rmf * (direction < 0)).rolling(n, min_periods=n).sum()
    ratio = pos_mf / neg_mf.replace(0, np.nan)
    return 100 - 100 / (1 + ratio)


def _force_index(df: pd.DataFrame, n: int) -> pd.Series:
    return (df["close"].diff() * df["volume"]).ewm(span=n, adjust=False, min_periods=n).mean()


def _chaikin_osc(df: pd.DataFrame, fast: int, slow: int) -> pd.Series:
    h, l, c, v = df["high"], df["low"], df["close"], df["volume"]
    mfm = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    adl = (mfm * v).cumsum()
    return _ema(adl, fast) - _ema(adl, slow)


def _trix(s: pd.Series, n: int) -> pd.Series:
    e1 = _ema(s, n)
    e2 = _ema(e1, n)
    e3 = _ema(e2, n)
    return e3.pct_change()


def _aroon(df: pd.DataFrame, n: int):
    high_idx = df["high"].rolling(n + 1, min_periods=n + 1).apply(np.argmax, raw=True)
    low_idx = df["low"].rolling(n + 1, min_periods=n + 1).apply(np.argmin, raw=True)
    aroon_up = 100 * high_idx / n
    aroon_dn = 100 * low_idx / n
    return aroon_up, aroon_dn


def _vortex(df: pd.DataFrame, n: int):
    h, l, c = df["high"], df["low"], df["close"]
    tr = _true_range(df)
    vm_plus = (h - l.shift(1)).abs()
    vm_minus = (l - h.shift(1)).abs()
    sum_tr = tr.rolling(n, min_periods=n).sum()
    vi_plus = vm_plus.rolling(n, min_periods=n).sum() / sum_tr
    vi_minus = vm_minus.rolling(n, min_periods=n).sum() / sum_tr
    return vi_plus, vi_minus


def _supertrend(df: pd.DataFrame, n: int, mult: float) -> pd.Series:
    """Returns +1 when in uptrend, -1 in downtrend."""
    a = _atr(df, n)
    hl2 = (df["high"] + df["low"]) / 2
    upper = hl2 + mult * a
    lower = hl2 - mult * a

    c = df["close"].values
    up = upper.values
    lo = lower.values
    n_obs = len(df)
    trend = np.zeros(n_obs)
    if n_obs == 0:
        return pd.Series(trend, index=df.index)
    trend[0] = 1
    final_up = up[0]
    final_lo = lo[0]
    for i in range(1, n_obs):
        if np.isnan(up[i]) or np.isnan(lo[i]):
            trend[i] = trend[i - 1]
            final_up = up[i] if not np.isnan(up[i]) else final_up
            final_lo = lo[i] if not np.isnan(lo[i]) else final_lo
            continue
        final_up = min(up[i], final_up) if c[i - 1] < final_up else up[i]
        final_lo = max(lo[i], final_lo) if c[i - 1] > final_lo else lo[i]
        if trend[i - 1] == 1:
            trend[i] = -1 if c[i] < final_lo else 1
        else:
            trend[i] = 1 if c[i] > final_up else -1
    return pd.Series(trend, index=df.index)


def _parabolic_sar(df: pd.DataFrame, step: float = 0.02, max_step: float = 0.2) -> pd.Series:
    """Returns +1 when SAR is below price (long), -1 when above (short)."""
    h = df["high"].values
    l = df["low"].values
    n = len(df)
    out = np.zeros(n)
    if n == 0:
        return pd.Series(out, index=df.index)
    long = True
    af = step
    ep = h[0]
    sar = l[0]
    out[0] = 1
    for i in range(1, n):
        prev_sar = sar
        sar = prev_sar + af * (ep - prev_sar)
        if long:
            sar = min(sar, l[i - 1], l[max(i - 2, 0)])
            if l[i] < sar:
                long = False
                sar = ep
                ep = l[i]
                af = step
            else:
                if h[i] > ep:
                    ep = h[i]
                    af = min(af + step, max_step)
        else:
            sar = max(sar, h[i - 1], h[max(i - 2, 0)])
            if h[i] > sar:
                long = True
                sar = ep
                ep = h[i]
                af = step
            else:
                if l[i] < ep:
                    ep = l[i]
                    af = min(af + step, max_step)
        out[i] = 1 if long else -1
    return pd.Series(out, index=df.index)


def _kama(s: pd.Series, n: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    change = (s - s.shift(n)).abs()
    volatility = s.diff().abs().rolling(n, min_periods=n).sum()
    er = change / volatility.replace(0, np.nan)
    fast_sc = 2 / (fast + 1)
    slow_sc = 2 / (slow + 1)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
    kama = pd.Series(np.nan, index=s.index)
    vals = s.values
    sc_v = sc.values
    started = False
    prev = np.nan
    for i in range(len(s)):
        if not started:
            if not np.isnan(sc_v[i]):
                prev = vals[i]
                started = True
                kama.iloc[i] = prev
        else:
            if np.isnan(sc_v[i]):
                kama.iloc[i] = prev
            else:
                prev = prev + sc_v[i] * (vals[i] - prev)
                kama.iloc[i] = prev
    return kama


def _linreg_slope(s: pd.Series, n: int) -> pd.Series:
    x = np.arange(n, dtype=float)
    x_mean = x.mean()
    denom = ((x - x_mean) ** 2).sum()

    def _slope(arr):
        y_mean = arr.mean()
        return ((x - x_mean) * (arr - y_mean)).sum() / denom

    return s.rolling(n, min_periods=n).apply(_slope, raw=True)


def _ultimate_osc(df: pd.DataFrame, n1: int = 7, n2: int = 14, n3: int = 28) -> pd.Series:
    pc = df["close"].shift(1)
    bp = df["close"] - pd.concat([df["low"], pc], axis=1).min(axis=1)
    tr = pd.concat([df["high"], pc], axis=1).max(axis=1) - pd.concat([df["low"], pc], axis=1).min(axis=1)
    avg1 = bp.rolling(n1, min_periods=n1).sum() / tr.rolling(n1, min_periods=n1).sum()
    avg2 = bp.rolling(n2, min_periods=n2).sum() / tr.rolling(n2, min_periods=n2).sum()
    avg3 = bp.rolling(n3, min_periods=n3).sum() / tr.rolling(n3, min_periods=n3).sum()
    return 100 * (4 * avg1 + 2 * avg2 + avg3) / 7


def _connors_rsi(s: pd.Series, n_rsi: int = 3, n_streak: int = 2, n_rank: int = 100) -> pd.Series:
    rsi_close = _rsi(s, n_rsi)
    diff = s.diff()
    streak = np.zeros(len(s))
    for i in range(1, len(s)):
        if diff.iloc[i] > 0:
            streak[i] = streak[i - 1] + 1 if streak[i - 1] >= 0 else 1
        elif diff.iloc[i] < 0:
            streak[i] = streak[i - 1] - 1 if streak[i - 1] <= 0 else -1
        else:
            streak[i] = 0
    streak_s = pd.Series(streak, index=s.index)
    rsi_streak = _rsi(streak_s, n_streak)
    pct_rank = s.pct_change().rolling(n_rank, min_periods=n_rank).apply(
        lambda x: (x[-1] > x[:-1]).mean() * 100, raw=True
    )
    return (rsi_close + rsi_streak + pct_rank) / 3


def _ichimoku(df: pd.DataFrame, t: int = 9, k: int = 26, s: int = 52):
    h, l = df["high"], df["low"]
    tenkan = (h.rolling(t, min_periods=t).max() + l.rolling(t, min_periods=t).min()) / 2
    kijun = (h.rolling(k, min_periods=k).max() + l.rolling(k, min_periods=k).min()) / 2
    span_a = ((tenkan + kijun) / 2).shift(k)
    span_b = ((h.rolling(s, min_periods=s).max() + l.rolling(s, min_periods=s).min()) / 2).shift(k)
    return tenkan, kijun, span_a, span_b


# =============================================================================
# TREND strategies
# =============================================================================

def s_ma_crossover(df: pd.DataFrame, fast: int = 20, slow: int = 50) -> pd.Series:
    f = _sma(df["close"], fast)
    s = _sma(df["close"], slow)
    return np.sign(f - s).fillna(0.0)


def s_ts_momentum(df: pd.DataFrame, lookback: int = 120) -> pd.Series:
    ret = df["close"].pct_change(lookback)
    return np.sign(ret).fillna(0.0)


def s_roc_momentum(df: pd.DataFrame, lookback: int = 20, threshold: float = 0.0) -> pd.Series:
    roc = df["close"].pct_change(lookback)
    pos = pd.Series(0.0, index=df.index)
    pos[roc > threshold] = 1.0
    pos[roc < -threshold] = -1.0
    return pos


def s_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    _, _, hist = _macd(df["close"], fast, slow, signal)
    return np.sign(hist).fillna(0.0)


def s_donchian_breakout(df: pd.DataFrame, lookback: int = 20) -> pd.Series:
    upper = df["high"].rolling(lookback, min_periods=lookback).max().shift(1)
    lower = df["low"].rolling(lookback, min_periods=lookback).min().shift(1)
    pos = pd.Series(np.nan, index=df.index)
    pos[df["close"] > upper] = 1.0
    pos[df["close"] < lower] = -1.0
    return pos.ffill().fillna(0.0)


def s_bollinger_breakout(df: pd.DataFrame, lookback: int = 20, k: float = 2.0) -> pd.Series:
    _, up, lo, _ = _bollinger(df["close"], lookback, k)
    pos = pd.Series(np.nan, index=df.index)
    pos[df["close"] > up] = 1.0
    pos[df["close"] < lo] = -1.0
    return pos.ffill().fillna(0.0)


def s_supertrend(df: pd.DataFrame, n: int = 10, mult: float = 3.0) -> pd.Series:
    return _supertrend(df, n, mult)


def s_parabolic_sar(df: pd.DataFrame, step: float = 0.02, max_step: float = 0.2) -> pd.Series:
    return _parabolic_sar(df, step, max_step)


def s_adx_trend(df: pd.DataFrame, n: int = 14, threshold: float = 25.0) -> pd.Series:
    adx, plus_di, minus_di = _adx(df, n)
    pos = pd.Series(0.0, index=df.index)
    long = (adx > threshold) & (plus_di > minus_di)
    short = (adx > threshold) & (minus_di > plus_di)
    pos[long] = 1.0
    pos[short] = -1.0
    return pos


def s_ichimoku(df: pd.DataFrame, t: int = 9, k: int = 26, s: int = 52) -> pd.Series:
    tenkan, kijun, span_a, span_b = _ichimoku(df, t, k, s)
    cloud_top = pd.concat([span_a, span_b], axis=1).max(axis=1)
    cloud_bot = pd.concat([span_a, span_b], axis=1).min(axis=1)
    pos = pd.Series(0.0, index=df.index)
    pos[(df["close"] > cloud_top) & (tenkan > kijun)] = 1.0
    pos[(df["close"] < cloud_bot) & (tenkan < kijun)] = -1.0
    return pos


def s_linreg_slope(df: pd.DataFrame, lookback: int = 30) -> pd.Series:
    slope = _linreg_slope(df["close"], lookback)
    return np.sign(slope).fillna(0.0)


def s_aroon(df: pd.DataFrame, lookback: int = 25) -> pd.Series:
    up, dn = _aroon(df, lookback)
    pos = pd.Series(0.0, index=df.index)
    pos[(up > 70) & (dn < 30)] = 1.0
    pos[(dn > 70) & (up < 30)] = -1.0
    return pos


def s_vortex(df: pd.DataFrame, lookback: int = 14) -> pd.Series:
    vi_plus, vi_minus = _vortex(df, lookback)
    return np.sign(vi_plus - vi_minus).fillna(0.0)


def s_trix(df: pd.DataFrame, n: int = 15) -> pd.Series:
    return np.sign(_trix(df["close"], n)).fillna(0.0)


def s_hull_ma(df: pd.DataFrame, n: int = 16) -> pd.Series:
    h = _hull(df["close"], n)
    return np.sign(h.diff()).fillna(0.0)


def s_kama(df: pd.DataFrame, n: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    k = _kama(df["close"], n, fast, slow)
    return np.sign(k.diff()).fillna(0.0)


def s_turtle(df: pd.DataFrame, entry: int = 20, exit_: int = 10) -> pd.Series:
    """Classic Turtle: enter on n-day high/low breakout, exit on opposite m-day."""
    entry_hi = df["high"].rolling(entry, min_periods=entry).max().shift(1)
    entry_lo = df["low"].rolling(entry, min_periods=entry).min().shift(1)
    exit_hi = df["high"].rolling(exit_, min_periods=exit_).max().shift(1)
    exit_lo = df["low"].rolling(exit_, min_periods=exit_).min().shift(1)
    pos = np.zeros(len(df))
    c = df["close"].values
    eh, el, xh, xl = entry_hi.values, entry_lo.values, exit_hi.values, exit_lo.values
    state = 0
    for i in range(len(df)):
        if state == 0:
            if not np.isnan(eh[i]) and c[i] > eh[i]:
                state = 1
            elif not np.isnan(el[i]) and c[i] < el[i]:
                state = -1
        elif state == 1:
            if not np.isnan(xl[i]) and c[i] < xl[i]:
                state = 0
        elif state == -1:
            if not np.isnan(xh[i]) and c[i] > xh[i]:
                state = 0
        pos[i] = state
    return pd.Series(pos, index=df.index)


def s_dual_momentum(df: pd.DataFrame, lookback: int = 126) -> pd.Series:
    """Dual momentum (single-asset version): long only if both 12m abs and short-term
    momentum agree; flat otherwise (no shorts)."""
    long_mom = df["close"].pct_change(lookback)
    short_mom = df["close"].pct_change(max(lookback // 4, 5))
    pos = pd.Series(0.0, index=df.index)
    pos[(long_mom > 0) & (short_mom > 0)] = 1.0
    return pos


def s_elder_ray(df: pd.DataFrame, n: int = 13) -> pd.Series:
    e = _ema(df["close"], n)
    bull = df["high"] - e
    bear = df["low"] - e
    pos = pd.Series(0.0, index=df.index)
    pos[(e.diff() > 0) & (bear < 0) & (bull > 0)] = 1.0
    pos[(e.diff() < 0) & (bull > 0) & (bear < 0)] = -1.0
    return pos


# =============================================================================
# MEAN REVERSION strategies
# =============================================================================

def s_rsi_revert(df: pd.DataFrame, n: int = 14, lo: float = 30.0, hi: float = 70.0) -> pd.Series:
    r = _rsi(df["close"], n)
    pos = pd.Series(np.nan, index=df.index)
    pos[r < lo] = 1.0
    pos[r > hi] = -1.0
    pos[(r > 50) & (r < hi)] = pos[(r > 50) & (r < hi)].where(~pos[(r > 50) & (r < hi)].isna(), 0.0)
    return pos.ffill().fillna(0.0)


def s_bollinger_revert(df: pd.DataFrame, n: int = 20, k: float = 2.0) -> pd.Series:
    m, up, lo, _ = _bollinger(df["close"], n, k)
    pos = pd.Series(np.nan, index=df.index)
    pos[df["close"] < lo] = 1.0
    pos[df["close"] > up] = -1.0
    pos[(df["close"] > m) & (pos.shift(1) == 1.0)] = 0.0
    pos[(df["close"] < m) & (pos.shift(1) == -1.0)] = 0.0
    return pos.ffill().fillna(0.0)


def s_zscore_revert(df: pd.DataFrame, n: int = 20, threshold: float = 1.5) -> pd.Series:
    z = _zscore(df["close"], n)
    pos = pd.Series(np.nan, index=df.index)
    pos[z < -threshold] = 1.0
    pos[z > threshold] = -1.0
    pos[z.abs() < 0.2] = 0.0
    return pos.ffill().fillna(0.0)


def s_stochastic(df: pd.DataFrame, n: int = 14, lo: float = 20.0, hi: float = 80.0) -> pd.Series:
    k, d = _stoch(df, n)
    pos = pd.Series(np.nan, index=df.index)
    pos[(k < lo) & (k > d)] = 1.0
    pos[(k > hi) & (k < d)] = -1.0
    return pos.ffill().fillna(0.0)


def s_cci(df: pd.DataFrame, n: int = 20, threshold: float = 100.0) -> pd.Series:
    c = _cci(df, n)
    pos = pd.Series(np.nan, index=df.index)
    pos[c < -threshold] = 1.0
    pos[c > threshold] = -1.0
    pos[c.abs() < 20] = 0.0
    return pos.ffill().fillna(0.0)


def s_williams_r(df: pd.DataFrame, n: int = 14, lo: float = -80.0, hi: float = -20.0) -> pd.Series:
    w = _williams_r(df, n)
    pos = pd.Series(np.nan, index=df.index)
    pos[w < lo] = 1.0
    pos[w > hi] = -1.0
    return pos.ffill().fillna(0.0)


def s_keltner_revert(df: pd.DataFrame, n: int = 20, k: float = 2.0) -> pd.Series:
    mid, up, lo = _keltner(df, n, k)
    pos = pd.Series(np.nan, index=df.index)
    pos[df["close"] < lo] = 1.0
    pos[df["close"] > up] = -1.0
    pos[(df["close"] > mid) & (pos.shift(1) == 1.0)] = 0.0
    pos[(df["close"] < mid) & (pos.shift(1) == -1.0)] = 0.0
    return pos.ffill().fillna(0.0)


def s_vwap_revert(df: pd.DataFrame, n: int = 20, threshold: float = 0.02) -> pd.Series:
    v = _vwap_rolling(df, n)
    dev = (df["close"] - v) / v
    pos = pd.Series(0.0, index=df.index)
    pos[dev < -threshold] = 1.0
    pos[dev > threshold] = -1.0
    return pos


def s_percent_b(df: pd.DataFrame, n: int = 20, k: float = 2.0) -> pd.Series:
    _, up, lo, _ = _bollinger(df["close"], n, k)
    pb = (df["close"] - lo) / (up - lo).replace(0, np.nan)
    pos = pd.Series(0.0, index=df.index)
    pos[pb < 0.1] = 1.0
    pos[pb > 0.9] = -1.0
    return pos


def s_connors_rsi(df: pd.DataFrame, n_rsi: int = 3, n_streak: int = 2, n_rank: int = 100,
                  lo: float = 10.0, hi: float = 90.0) -> pd.Series:
    cr = _connors_rsi(df["close"], n_rsi, n_streak, n_rank)
    pos = pd.Series(np.nan, index=df.index)
    pos[cr < lo] = 1.0
    pos[cr > hi] = -1.0
    return pos.ffill().fillna(0.0)


def s_ultimate_oscillator(df: pd.DataFrame, n1: int = 7, n2: int = 14, n3: int = 28,
                          lo: float = 30.0, hi: float = 70.0) -> pd.Series:
    uo = _ultimate_osc(df, n1, n2, n3)
    pos = pd.Series(np.nan, index=df.index)
    pos[uo < lo] = 1.0
    pos[uo > hi] = -1.0
    return pos.ffill().fillna(0.0)


def s_gap_fade(df: pd.DataFrame, threshold: float = 0.01) -> pd.Series:
    gap = (df["open"] - df["close"].shift(1)) / df["close"].shift(1)
    pos = pd.Series(0.0, index=df.index)
    pos[gap > threshold] = -1.0
    pos[gap < -threshold] = 1.0
    return pos


# =============================================================================
# VOLUME strategies
# =============================================================================

def s_obv_trend(df: pd.DataFrame, n: int = 20) -> pd.Series:
    obv = _obv(df)
    return np.sign(obv - _sma(obv, n)).fillna(0.0)


def s_cmf(df: pd.DataFrame, n: int = 20, threshold: float = 0.05) -> pd.Series:
    c = _cmf(df, n)
    pos = pd.Series(0.0, index=df.index)
    pos[c > threshold] = 1.0
    pos[c < -threshold] = -1.0
    return pos


def s_mfi(df: pd.DataFrame, n: int = 14, lo: float = 20.0, hi: float = 80.0) -> pd.Series:
    m = _mfi(df, n)
    pos = pd.Series(np.nan, index=df.index)
    pos[m < lo] = 1.0
    pos[m > hi] = -1.0
    return pos.ffill().fillna(0.0)


def s_volume_surge(df: pd.DataFrame, n: int = 20, mult: float = 2.0) -> pd.Series:
    """Trade direction of price move when volume spikes."""
    vol_avg = _sma(df["volume"], n)
    surge = df["volume"] > mult * vol_avg
    direction = np.sign(df["close"].diff()).fillna(0.0)
    pos = pd.Series(np.nan, index=df.index)
    pos[surge & (direction > 0)] = 1.0
    pos[surge & (direction < 0)] = -1.0
    return pos.ffill().fillna(0.0)


def s_force_index(df: pd.DataFrame, n: int = 13) -> pd.Series:
    return np.sign(_force_index(df, n)).fillna(0.0)


def s_chaikin_osc(df: pd.DataFrame, fast: int = 3, slow: int = 10) -> pd.Series:
    return np.sign(_chaikin_osc(df, fast, slow)).fillna(0.0)


# =============================================================================
# VOLATILITY strategies
# =============================================================================

def s_atr_breakout(df: pd.DataFrame, n: int = 14, mult: float = 1.5) -> pd.Series:
    a = _atr(df, n)
    ref = df["close"].shift(1)
    pos = pd.Series(np.nan, index=df.index)
    pos[df["close"] > ref + mult * a] = 1.0
    pos[df["close"] < ref - mult * a] = -1.0
    return pos.ffill().fillna(0.0)


def s_volatility_breakout(df: pd.DataFrame, n: int = 20, k: float = 0.5) -> pd.Series:
    """Larry Williams style: trade if today's move > k * yesterday's range."""
    rng = (df["high"] - df["low"]).shift(1)
    open_ = df["open"]
    pos = pd.Series(0.0, index=df.index)
    pos[df["close"] > open_ + k * rng] = 1.0
    pos[df["close"] < open_ - k * rng] = -1.0
    return pos


def s_squeeze_breakout(df: pd.DataFrame, n: int = 20, k_bb: float = 2.0, k_kc: float = 1.5) -> pd.Series:
    """TTM squeeze: when Bollinger bands sit inside Keltner channels, market is coiled.
    Trade the breakout direction after the squeeze releases."""
    _, bb_up, bb_lo, _ = _bollinger(df["close"], n, k_bb)
    _, kc_up, kc_lo = _keltner(df, n, k_kc)
    in_squeeze = (bb_up < kc_up) & (bb_lo > kc_lo)
    released = in_squeeze.shift(1).fillna(False) & ~in_squeeze
    mom = df["close"] - _sma(df["close"], n)
    pos = pd.Series(np.nan, index=df.index)
    pos[released & (mom > 0)] = 1.0
    pos[released & (mom < 0)] = -1.0
    return pos.ffill().fillna(0.0)


# =============================================================================
# PATTERN strategies
# =============================================================================

def s_engulfing(df: pd.DataFrame, confirm: int = 1) -> pd.Series:
    o, c = df["open"], df["close"]
    body = (c - o)
    prev_body = body.shift(1)
    bullish = (prev_body < 0) & (body > 0) & (c > o.shift(1)) & (o < c.shift(1))
    bearish = (prev_body > 0) & (body < 0) & (c < o.shift(1)) & (o > c.shift(1))
    pos = pd.Series(np.nan, index=df.index)
    pos[bullish] = 1.0
    pos[bearish] = -1.0
    return pos.ffill(limit=confirm).fillna(0.0)


def s_three_bar_reversal(df: pd.DataFrame, hold: int = 3) -> pd.Series:
    c = df["close"]
    down3 = (c.diff() < 0) & (c.diff().shift(1) < 0) & (c.diff().shift(2) < 0)
    up3 = (c.diff() > 0) & (c.diff().shift(1) > 0) & (c.diff().shift(2) > 0)
    bullish_reversal = down3.shift(1).fillna(False) & (c > c.shift(1))
    bearish_reversal = up3.shift(1).fillna(False) & (c < c.shift(1))
    pos = pd.Series(np.nan, index=df.index)
    pos[bullish_reversal] = 1.0
    pos[bearish_reversal] = -1.0
    return pos.ffill(limit=hold).fillna(0.0)


def s_higher_highs_lows(df: pd.DataFrame, lookback: int = 10) -> pd.Series:
    hh = df["high"].rolling(lookback, min_periods=lookback).max()
    ll = df["low"].rolling(lookback, min_periods=lookback).min()
    is_hh = df["high"] >= hh
    is_ll = df["low"] <= ll
    pos = pd.Series(np.nan, index=df.index)
    pos[is_hh & (df["low"] > df["low"].shift(lookback))] = 1.0
    pos[is_ll & (df["high"] < df["high"].shift(lookback))] = -1.0
    return pos.ffill().fillna(0.0)


def s_pivot_bounce(df: pd.DataFrame, lookback: int = 20, tolerance: float = 0.005) -> pd.Series:
    pivot_hi = df["high"].rolling(lookback, min_periods=lookback).max().shift(1)
    pivot_lo = df["low"].rolling(lookback, min_periods=lookback).min().shift(1)
    near_lo = (df["low"] - pivot_lo).abs() / pivot_lo < tolerance
    near_hi = (df["high"] - pivot_hi).abs() / pivot_hi < tolerance
    pos = pd.Series(np.nan, index=df.index)
    pos[near_lo & (df["close"] > df["open"])] = 1.0
    pos[near_hi & (df["close"] < df["open"])] = -1.0
    return pos.ffill(limit=lookback // 2).fillna(0.0)


# =============================================================================
# COMPOSITE strategies
# =============================================================================

def s_macd_rsi(df: pd.DataFrame, macd_fast: int = 12, macd_slow: int = 26, macd_sig: int = 9,
               rsi_n: int = 14, rsi_lo: float = 40.0, rsi_hi: float = 60.0) -> pd.Series:
    _, _, hist = _macd(df["close"], macd_fast, macd_slow, macd_sig)
    r = _rsi(df["close"], rsi_n)
    pos = pd.Series(0.0, index=df.index)
    pos[(hist > 0) & (r > rsi_hi)] = 1.0
    pos[(hist < 0) & (r < rsi_lo)] = -1.0
    return pos


def s_triple_screen(df: pd.DataFrame, trend_n: int = 50, osc_n: int = 14,
                    osc_lo: float = 30.0, osc_hi: float = 70.0) -> pd.Series:
    """Elder triple-screen: long-term trend (EMA slope) + intermediate oscillator
    + short trigger (today's close above/below yesterday's close)."""
    trend = _ema(df["close"], trend_n)
    trend_dir = np.sign(trend.diff())
    r = _rsi(df["close"], osc_n)
    trigger = df["close"] > df["close"].shift(1)
    pos = pd.Series(0.0, index=df.index)
    pos[(trend_dir > 0) & (r < osc_lo) & trigger] = 1.0
    pos[(trend_dir < 0) & (r > osc_hi) & ~trigger] = -1.0
    return pos


def s_chandelier(df: pd.DataFrame, n: int = 22, mult: float = 3.0) -> pd.Series:
    """Chandelier exit as a trailing-stop trend filter."""
    a = _atr(df, n)
    long_stop = df["high"].rolling(n, min_periods=n).max() - mult * a
    short_stop = df["low"].rolling(n, min_periods=n).min() + mult * a
    pos = pd.Series(np.nan, index=df.index)
    pos[df["close"] > long_stop.shift(1)] = 1.0
    pos[df["close"] < short_stop.shift(1)] = -1.0
    return pos.ffill().fillna(0.0)


# =============================================================================
# Parameter grid
# =============================================================================

def build_configs():
    cfgs = []

    # ---- TREND ----
    for fast, slow in [(5, 20), (10, 30), (20, 50), (10, 50), (20, 100), (50, 200)]:
        cfgs.append((f"ma_cross_{fast}_{slow}", s_ma_crossover, {"fast": fast, "slow": slow}, "TREND"))

    for lb in [20, 60, 120, 180, 252]:
        cfgs.append((f"ts_mom_{lb}", s_ts_momentum, {"lookback": lb}, "TREND"))

    for lb in [10, 20, 60, 120]:
        for th in [0.0, 0.02]:
            cfgs.append((f"roc_mom_{lb}_{th}", s_roc_momentum, {"lookback": lb, "threshold": th}, "TREND"))

    for fast, slow, sig in [(8, 21, 5), (12, 26, 9), (5, 35, 5), (19, 39, 9)]:
        cfgs.append((f"macd_{fast}_{slow}_{sig}", s_macd,
                     {"fast": fast, "slow": slow, "signal": sig}, "TREND"))

    for lb in [10, 20, 40, 55, 100]:
        cfgs.append((f"donchian_{lb}", s_donchian_breakout, {"lookback": lb}, "TREND"))

    for lb in [10, 20, 40]:
        for k in [2.0, 2.5]:
            cfgs.append((f"bb_brk_{lb}_{k}", s_bollinger_breakout, {"lookback": lb, "k": k}, "TREND"))

    for n in [7, 10, 14]:
        for m in [2.0, 3.0, 4.0]:
            cfgs.append((f"supertrend_{n}_{m}", s_supertrend, {"n": n, "mult": m}, "TREND"))

    for step, mx in [(0.01, 0.1), (0.02, 0.2), (0.03, 0.3), (0.02, 0.4)]:
        cfgs.append((f"psar_{step}_{mx}", s_parabolic_sar, {"step": step, "max_step": mx}, "TREND"))

    for n in [10, 14, 20]:
        for th in [20.0, 25.0]:
            cfgs.append((f"adx_{n}_{th}", s_adx_trend, {"n": n, "threshold": th}, "TREND"))

    for t, k, s in [(9, 26, 52), (7, 22, 44), (12, 30, 60)]:
        cfgs.append((f"ichimoku_{t}_{k}_{s}", s_ichimoku, {"t": t, "k": k, "s": s}, "TREND"))

    for lb in [10, 20, 30, 60, 90]:
        cfgs.append((f"linreg_{lb}", s_linreg_slope, {"lookback": lb}, "TREND"))

    for lb in [14, 25, 50, 80]:
        cfgs.append((f"aroon_{lb}", s_aroon, {"lookback": lb}, "TREND"))

    for lb in [7, 14, 21, 28]:
        cfgs.append((f"vortex_{lb}", s_vortex, {"lookback": lb}, "TREND"))

    for n in [9, 15, 21, 30]:
        cfgs.append((f"trix_{n}", s_trix, {"n": n}, "TREND"))

    for n in [9, 16, 25, 49]:
        cfgs.append((f"hull_{n}", s_hull_ma, {"n": n}, "TREND"))

    for n, fast, slow in [(10, 2, 30), (14, 2, 30), (20, 2, 30)]:
        cfgs.append((f"kama_{n}_{fast}_{slow}", s_kama,
                     {"n": n, "fast": fast, "slow": slow}, "TREND"))

    for entry, exit_ in [(20, 10), (55, 20), (40, 15)]:
        cfgs.append((f"turtle_{entry}_{exit_}", s_turtle, {"entry": entry, "exit_": exit_}, "TREND"))

    for lb in [63, 126, 189, 252]:
        cfgs.append((f"dual_mom_{lb}", s_dual_momentum, {"lookback": lb}, "TREND"))

    for n in [9, 13, 20]:
        cfgs.append((f"elder_ray_{n}", s_elder_ray, {"n": n}, "TREND"))

    # ---- MEAN REVERSION ----
    for n in [7, 14, 21]:
        for lo, hi in [(30.0, 70.0), (20.0, 80.0)]:
            cfgs.append((f"rsi_rev_{n}_{int(lo)}_{int(hi)}", s_rsi_revert,
                         {"n": n, "lo": lo, "hi": hi}, "MEAN_REVERSION"))

    for n in [10, 20, 40]:
        for k in [1.5, 2.0]:
            cfgs.append((f"bb_rev_{n}_{k}", s_bollinger_revert, {"n": n, "k": k}, "MEAN_REVERSION"))

    for n in [10, 20, 40]:
        for th in [1.0, 1.5]:
            cfgs.append((f"z_rev_{n}_{th}", s_zscore_revert,
                         {"n": n, "threshold": th}, "MEAN_REVERSION"))

    for n in [9, 14, 21]:
        for lo, hi in [(20.0, 80.0), (15.0, 85.0)]:
            cfgs.append((f"stoch_{n}_{int(lo)}_{int(hi)}", s_stochastic,
                         {"n": n, "lo": lo, "hi": hi}, "MEAN_REVERSION"))

    for n in [14, 20, 30]:
        for th in [100.0, 150.0]:
            cfgs.append((f"cci_{n}_{int(th)}", s_cci, {"n": n, "threshold": th}, "MEAN_REVERSION"))

    for n in [10, 14, 21, 28]:
        cfgs.append((f"willr_{n}", s_williams_r, {"n": n}, "MEAN_REVERSION"))

    for n in [14, 20]:
        for k in [1.5, 2.0, 2.5]:
            cfgs.append((f"keltner_rev_{n}_{k}", s_keltner_revert,
                         {"n": n, "k": k}, "MEAN_REVERSION"))

    for n in [10, 20, 40]:
        cfgs.append((f"vwap_rev_{n}", s_vwap_revert, {"n": n, "threshold": 0.02}, "MEAN_REVERSION"))

    for n, k in [(20, 2.0), (10, 2.0), (30, 2.5)]:
        cfgs.append((f"pctb_{n}_{k}", s_percent_b, {"n": n, "k": k}, "MEAN_REVERSION"))

    for nr, ns, nrk in [(3, 2, 100), (5, 3, 100), (3, 2, 50)]:
        cfgs.append((f"connors_{nr}_{ns}_{nrk}", s_connors_rsi,
                     {"n_rsi": nr, "n_streak": ns, "n_rank": nrk}, "MEAN_REVERSION"))

    for n1, n2, n3 in [(7, 14, 28), (5, 10, 20), (10, 20, 40)]:
        cfgs.append((f"ultosc_{n1}_{n2}_{n3}", s_ultimate_oscillator,
                     {"n1": n1, "n2": n2, "n3": n3}, "MEAN_REVERSION"))

    for th in [0.005, 0.01, 0.02]:
        cfgs.append((f"gap_fade_{th}", s_gap_fade, {"threshold": th}, "MEAN_REVERSION"))

    # ---- VOLUME ----
    for n in [10, 20, 50, 100]:
        cfgs.append((f"obv_trend_{n}", s_obv_trend, {"n": n}, "VOLUME"))

    for n in [10, 20, 40]:
        for th in [0.05, 0.1]:
            cfgs.append((f"cmf_{n}_{th}", s_cmf, {"n": n, "threshold": th}, "VOLUME"))

    for n in [9, 14, 21]:
        for lo, hi in [(20.0, 80.0), (15.0, 85.0)]:
            cfgs.append((f"mfi_{n}_{int(lo)}_{int(hi)}", s_mfi,
                         {"n": n, "lo": lo, "hi": hi}, "VOLUME"))

    for n in [10, 20, 50]:
        for m in [1.5, 2.0]:
            cfgs.append((f"vol_surge_{n}_{m}", s_volume_surge, {"n": n, "mult": m}, "VOLUME"))

    for n in [9, 13, 20]:
        cfgs.append((f"force_idx_{n}", s_force_index, {"n": n}, "VOLUME"))

    for f, s in [(3, 10), (5, 20), (10, 30)]:
        cfgs.append((f"chaikin_osc_{f}_{s}", s_chaikin_osc, {"fast": f, "slow": s}, "VOLUME"))

    # ---- VOLATILITY ----
    for n in [10, 14, 20]:
        for m in [1.0, 1.5]:
            cfgs.append((f"atr_brk_{n}_{m}", s_atr_breakout, {"n": n, "mult": m}, "VOLATILITY"))

    for n in [10, 20, 40]:
        for k in [0.4, 0.6]:
            cfgs.append((f"vol_brk_{n}_{k}", s_volatility_breakout, {"n": n, "k": k}, "VOLATILITY"))

    for n in [10, 20, 30]:
        cfgs.append((f"squeeze_{n}", s_squeeze_breakout,
                     {"n": n, "k_bb": 2.0, "k_kc": 1.5}, "VOLATILITY"))

    # ---- PATTERN ----
    for confirm in [1, 3]:
        cfgs.append((f"engulfing_h{confirm}", s_engulfing, {"confirm": confirm}, "PATTERN"))

    for hold in [2, 5]:
        cfgs.append((f"three_bar_rev_h{hold}", s_three_bar_reversal, {"hold": hold}, "PATTERN"))

    for lb in [10, 20, 50]:
        cfgs.append((f"hh_hl_{lb}", s_higher_highs_lows, {"lookback": lb}, "PATTERN"))

    for lb in [10, 20, 40]:
        cfgs.append((f"pivot_bounce_{lb}", s_pivot_bounce,
                     {"lookback": lb, "tolerance": 0.005}, "PATTERN"))

    # ---- COMPOSITE ----
    for mf, ms, msig in [(12, 26, 9), (8, 21, 5), (5, 35, 5)]:
        cfgs.append((f"macd_rsi_{mf}_{ms}_{msig}", s_macd_rsi,
                     {"macd_fast": mf, "macd_slow": ms, "macd_sig": msig,
                      "rsi_n": 14, "rsi_lo": 40.0, "rsi_hi": 60.0}, "COMPOSITE"))

    for tn in [30, 50, 100]:
        cfgs.append((f"triple_screen_{tn}", s_triple_screen,
                     {"trend_n": tn, "osc_n": 14, "osc_lo": 30.0, "osc_hi": 70.0}, "COMPOSITE"))

    for n, m in [(14, 3.0), (22, 3.0), (22, 4.0)]:
        cfgs.append((f"chandelier_{n}_{m}", s_chandelier, {"n": n, "mult": m}, "COMPOSITE"))

    # Finalize: discretize to {-1, 0, +1} and shift by 1 to remove look-ahead.
    return [(name, _wrap(fn), params, cat) for name, fn, params, cat in cfgs]


if __name__ == "__main__":
    print(f"Downloading universe: {len(UNIVERSE)} tickers")
    data = download_data()
    print(f"Kept {len(data)} assets with >= {MIN_BARS} bars:")
    for t, df in sorted(data.items()):
        print(f"  {t:<10} {len(df):>5} bars  {df.index[0].date()} -> {df.index[-1].date()}")

    configs = build_configs()
    counts = Counter(c[3] for c in configs)
    print()
    print(f"Total configs: {len(configs)}")
    for cat in ["TREND", "MEAN_REVERSION", "VOLUME", "VOLATILITY", "PATTERN", "COMPOSITE"]:
        print(f"  {cat:<16} {counts.get(cat, 0)}")
    print(f"Total backtests = {len(configs)} x {len(data)} = {len(configs) * len(data)}")
