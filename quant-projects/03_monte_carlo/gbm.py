"""Project 3: Monte Carlo Price Simulator (Geometric Brownian Motion).
Usage: python gbm.py JPM   (or: python gbm.py --offline)"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import fetch_live, synthetic_prices, apply_style

TD = 252
OUT = os.path.join(HERE, "outputs")


def estimate(prices):
    """Annual drift mu and volatility sigma from log returns.
    Under GBM the mean log return per year is mu - sigma^2/2, so mu = mean_log*252 + sigma^2/2."""
    lr = np.log(prices / prices.shift(1)).dropna()
    sigma = float(lr.std(ddof=1) * np.sqrt(TD))
    mu = float(lr.mean() * TD + 0.5 * sigma ** 2)
    return mu, sigma


def simulate(s0, mu, sigma, days, n_paths, seed=None):
    """All paths at once: one (n_paths x days) array of shocks, cumulative-summed log steps, exponentiated.
    Returns an array of shape (n_paths, days + 1) whose first column is s0."""
    dt = 1 / TD
    z = np.random.default_rng(seed).standard_normal((n_paths, days))
    steps = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z
    paths = s0 * np.exp(np.cumsum(steps, axis=1))
    return np.hstack([np.full((n_paths, 1), float(s0)), paths])


def bands(paths, q=(5, 50, 95)):
    """Percentile across paths at every day. Rows follow q."""
    return np.percentile(paths, q, axis=0)


def summary(paths, s0):
    end = paths[:, -1]
    var95 = s0 - np.percentile(end, 5)
    return {"Start price": s0, "5th pct": np.percentile(end, 5), "Median": np.median(end), "Mean": end.mean(),
            "95th pct": np.percentile(end, 95), "P(end below start)": float((end < s0).mean()),
            "P(end down 20%+)": float((end < 0.8 * s0).mean()), "P(end up 20%+)": float((end > 1.2 * s0).mean()),
            "95% one-year VaR (per share)": float(var95),
            "95% expected shortfall (per share)": float(s0 - end[end <= np.percentile(end, 5)].mean())}


def drift_sensitivity(s0, sigma, drifts, n_paths=10_000, seed=42):
    """The historical drift is noisy, so show how the one-year picture changes under other drifts."""
    rows = {}
    for mu in drifts:
        s = summary(simulate(s0, mu, sigma, TD, n_paths, seed=seed), s0)
        rows[f"{mu:.1%}"] = {k: s[k] for k in ("5th pct", "Median", "95th pct", "P(end below start)", "P(end down 20%+)")}
    return pd.DataFrame(rows).T


def plot(hist, paths, b, ticker, path=os.path.join(OUT, "monte_carlo_bands.png"), n_show=60, note=""):
    apply_style()
    h = len(hist); x_hist = np.arange(-h + 1, 1); x_fut = np.arange(paths.shape[1])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x_hist, hist.values, c="#1A2230", lw=1.2, label="Last year of prices")
    ax.plot(x_fut, paths[:n_show].T, lw=.5, alpha=.25, c="#1B3A5C")
    ax.fill_between(x_fut, b[0], b[2], alpha=.22, color="#B08A3E", label="5th to 95th percentile")
    ax.plot(x_fut, b[1], c="#B5473A", lw=2, label="Median")
    ax.plot(x_fut, b[0], c="#B08A3E", lw=1); ax.plot(x_fut, b[2], c="#B08A3E", lw=1)
    ax.set(title=f"{ticker}: {paths.shape[0]:,} simulated one-year paths (GBM)",
           xlabel="Trading days from today", ylabel="Price (USD)")
    ax.legend(loc="upper left")
    if note: fig.text(0.01, 0.01, note, fontsize=7, color="#5D6675")
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(path); plt.close(fig)


def run(px, ticker, label="", synthetic=False, n_paths=10_000, seed=42):
    os.makedirs(OUT, exist_ok=True)
    mu, sigma = estimate(px); s0 = float(px.iloc[-1])
    paths = simulate(s0, mu, sigma, TD, n_paths, seed=seed); b = bands(paths)
    note = ("SYNTHETIC DATA, NOT REAL. " if synthetic else "") + label + f" Seed {seed}. Educational, not investment advice."
    plot(px.iloc[-TD:], paths, b, ticker, note=note)
    years = len(px) / TD
    return {"mu": mu, "sigma": sigma, "s0": s0, "drift_se": sigma / np.sqrt(years), "years": years,
            "last_date": px.index[-1].date(), "summary": summary(paths, s0),
            "sensitivity": drift_sensitivity(s0, sigma, (0.0, 0.08, mu), n_paths, seed)}


if __name__ == "__main__":
    offline = "--offline" in sys.argv; tick = [a for a in sys.argv[1:] if not a.startswith("--")]
    if offline:
        px, name, label = synthetic_prices()["CYCLIC"], "CYCLIC", "Invented prices."
    else:
        name = tick[0]; px = fetch_live(tick[:1]).iloc[:, 0]; label = "Yahoo Finance adjusted closes."
    res = run(px, name, label, synthetic=offline)
    print(f"Estimated drift {res['mu']:.1%}, volatility {res['sigma']:.1%} (annual), start price {res['s0']:.2f}")
    print(f"Standard error of the drift estimate: about {res['drift_se']:.1%} per year")
    for k, v in res["summary"].items(): print(f"{k:>36}: {v:.3f}")
    print("\nSame volatility, other drifts:\n" + res["sensitivity"].to_string(float_format=lambda x: f"{x:.3f}"))
