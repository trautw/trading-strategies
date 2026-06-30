# We're building a strategy testing system in Python,
# layers. This is Layer 1: the data and the
strategy library.
# Use yfinance, numpy, pandas. Keep modules importable by later
# layers. Build it as one script I can run in Claude Code.
DATA: download daily OHLCV with yfinance, auto_adjust=True,
9QQ, IWM, DIA), sector ETFs (XLK, XLF, XLE, XLV, XLI, XLU, XLY,
crypto (BTC-USD, ETH-USD), and large caps (AAPL, MSFT, NVDA, TSLA, AMZN, GOOGL, META, JPM). Skip any asset with under 500 bars.
Keep
Open/High/Low/Close/Volume so indicators that need
them Work.
STRATEGY LIBRARY: implement the full popular-retail spectrum.
Each strategy is a function that takes a price
dataframe plus its
parameters and returns a daily position series
in {-1, o, 1},
long / flat / short, with NO look-ahead (shift signals by one bar so today's position only uses data up to yesterday). Tag each one with a category: trend, meanrev, volume, volatility, pattern, or composite.

# The families to implement (these are the recognizable ones):
TREND: MA crossover, time-series momentum, ROC momentum, MACD,
Donchian breakout, Bollinger breakout, Supertrend, Parabolic SAR, ADX trend, Ichimoku, linreg slope, Aroon, Vortex,
TRIX, Hull MA,
KAMA, Turtle, Dual Momentum, Elder Ray.
MEAN REVERSION: RSI revert, Bollinger revert,
z-score revert,
stochastic, CCI, Williams %R, Keltner revert, VWAP revert, percent-B, Connors RSI, Ultimate Oscillator, gap fade.
VOLUME: OBV trend, Chaikin money flow, money flow index,
volume surge, Force Index, Chaikin oscillator.
VOLATILITY: ATR breakout, volatility breakout,
squeeze breakout.
PATTERN: engulfing, three-bar reversal, higher-highs/lows, pivot bounce.
COMPOSITE: MACD+RSI confirmation, triple-screen, chandelier.
PARAMETER GRID: give each family a small grid of
settings (e.g.
MA crossover over several fast/slow pairs, RSI
revert over a few
lookback and threshold combos). A build_configs()
function returns
(name, function, params, category) tuples. The grids should make the total land in the hundreds of configs, so that running every
config across all
assets gives you thousands of backtests.
Print the total count.
