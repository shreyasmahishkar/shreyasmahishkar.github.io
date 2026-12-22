"""Shared data helpers: live prices via yfinance, the 3-month T-bill rate from FRED,
and invented prices for offline testing only."""
import numpy as np
import pandas as pd

# One fixed window for every project, so every number can be reproduced.
START = "2021-12-21"
END = "2026-12-22"          # yfinance treats end as exclusive, so the last close is 2026-12-21


def fetch_live(tickers, start=START, end=END):
    """Adjusted daily closes, one column per ticker, dates aligned across markets."""
    import yfinance as yf
    tickers = list(tickers)
    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame(tickers[0])
    px = px[tickers].dropna(how="all").ffill().dropna()   # forward-fill holidays, drop the rest
    if px.empty:
        raise ValueError("No price data returned. Check tickers and your connection.")
    return px


def fetch_tbill(start=START, end=END):
    """Average 3-month Treasury bill rate (FRED series DTB3) over the window, as a decimal."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3&cosd={start}&coed={end}"
    df = pd.read_csv(url)
    rates = pd.to_numeric(df.iloc[:, 1], errors="coerce").dropna()
    if rates.empty:
        raise ValueError("FRED returned no T-bill data.")
    return float(rates.mean()) / 100, float(rates.iloc[-1]) / 100


def synthetic_prices(seed=11, days=1260):
    """OFFLINE TESTING ONLY. Five invented assets with correlated random returns. Never present as real."""
    names = ["ROCKET", "STEADY", "CYCLIC", "DEFENS", "FLAT"]
    mu = np.array([0.22, 0.10, 0.13, 0.07, 0.03])        # annual drift (invented)
    vol = np.array([0.45, 0.12, 0.28, 0.15, 0.05])       # annual volatility (invented)
    corr = np.array([[1.0, .2, .6, .2, .0],
                     [.2, 1.0, .3, .5, .1],
                     [.6, .3, 1.0, .3, .0],
                     [.2, .5, .3, 1.0, .1],
                     [.0, .1, .0, .1, 1.0]])
    cov_d = np.outer(vol, vol) * corr / 252
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal(mu / 252 - 0.5 * vol**2 / 252, cov_d, size=days)
    idx = pd.bdate_range(end="2026-12-04", periods=days)
    return pd.DataFrame(100 * np.exp(np.cumsum(z, axis=0)), index=idx, columns=names)


# Chart style shared by all three projects, matched to the portfolio site.
COLORS = ["#1B3A5C", "#B08A3E", "#2A7F7F", "#B5473A", "#6B5B95", "#7A7A7A", "#4C8C4A", "#C77D2E"]


def apply_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#E3E6EA", "grid.linewidth": 0.8,
        "axes.prop_cycle": mpl.cycler(color=COLORS), "legend.frameon": False,
    })
