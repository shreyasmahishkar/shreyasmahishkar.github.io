"""Project 2: Efficient Frontier Optimizer, with an out-of-sample test.
Usage: python frontier.py SPY AGG NVDA JPM KO GLD   (or: python frontier.py --offline)"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "01_sharpe_dashboard"))
import numpy as np, pandas as pd
from scipy.optimize import minimize
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from common import fetch_live, fetch_tbill, synthetic_prices, apply_style
from metrics import daily_returns, sharpe as realised_sharpe, annual_vol, max_drawdown

RF = 0.04   # overwritten by the FRED rate on a live run
TD = 252
OUT = os.path.join(HERE, "outputs")


def annualise(r):
    """Annual expected return vector (arithmetic) and annual covariance matrix from daily returns."""
    return r.mean() * TD, r.cov() * TD


def stats(w, mu, cov, rf=RF):
    """Return, volatility and Sharpe of one weight vector."""
    ret = float(np.dot(w, mu)); vol = float(np.sqrt(w @ cov.values @ w))
    return ret, vol, (ret - rf) / vol


def random_portfolios(mu, cov, rf=RF, n=20000, seed=1):
    """Long-only random weights (uniform on the simplex), scored in one vectorised step."""
    w = np.random.default_rng(seed).dirichlet(np.ones(len(mu)), n)
    ret = w @ mu.values
    vol = np.sqrt(np.einsum("ij,jk,ik->i", w, cov.values, w))     # w' Cov w for every row at once
    out = pd.DataFrame(w, columns=mu.index); out["Return"], out["Vol"], out["Sharpe"] = ret, vol, (ret - rf) / vol
    return out


def _solve(objective, k, extra=()):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra]
    res = minimize(objective, np.full(k, 1 / k), method="SLSQP", bounds=[(0, 1)] * k, constraints=cons)
    if not res.success: raise RuntimeError(f"Optimiser failed: {res.message}")
    return res.x


def max_sharpe(mu, cov, rf=RF):
    """The tangency portfolio: weights (long-only, sum to 1) that maximise the Sharpe ratio."""
    return _solve(lambda w: -stats(w, mu, cov, rf)[2], len(mu))


def min_vol(mu, cov):
    """The global minimum-variance portfolio."""
    return _solve(lambda w: w @ cov.values @ w, len(mu))


def frontier(mu, cov, points=40):
    """Lowest volatility for each target return between the min-vol portfolio and the best single asset."""
    lo = stats(min_vol(mu, cov), mu, cov)[0]; hi = mu.max(); rows = []
    for tgt in np.linspace(lo, hi * 0.999, points):
        w = _solve(lambda w: w @ cov.values @ w, len(mu), [{"type": "eq", "fun": lambda w, t=tgt: w @ mu.values - t}])
        rows.append((tgt, stats(w, mu, cov)[1]))
    return pd.DataFrame(rows, columns=["Return", "Vol"])


def out_of_sample(prices, rf=RF, split=0.6):
    """Optimise max-Sharpe on the first 60% of days only, then hold those weights on the last 40%
    and compare with equal weight. Daily rebalanced, no trading costs."""
    r = daily_returns(prices); cut = int(len(r) * split)
    train, test = r.iloc[:cut], r.iloc[cut:]
    mu_tr, cov_tr = annualise(train)
    w = pd.Series(max_sharpe(mu_tr, cov_tr, rf), index=r.columns)
    ew = pd.Series(1 / r.shape[1], index=r.columns)
    rows = {}
    for name, wt in (("Max Sharpe (trained on first 60%)", w), ("Equal weight", ew)):
        p_tr, p_te = train @ wt, test @ wt
        rows[name] = {"Train Sharpe": realised_sharpe(p_tr, rf), "Test Sharpe": realised_sharpe(p_te, rf),
                      "Test return (ann.)": p_te.mean() * TD, "Test vol": annual_vol(p_te),
                      "Test max drawdown": max_drawdown(p_te)}
    meta = {"train": (train.index[0].date(), train.index[-1].date(), len(train)),
            "test": (test.index[0].date(), test.index[-1].date(), len(test))}
    return w, pd.DataFrame(rows).T, meta


def plot(mu, cov, cloud, front, w_ms, w_mv, path=os.path.join(OUT, "efficient_frontier.png"), note=""):
    apply_style()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sc = ax.scatter(cloud.Vol, cloud.Return, c=cloud.Sharpe, s=3, cmap="viridis", alpha=.6)
    fig.colorbar(sc, label="Sharpe")
    ax.plot(front.Vol, front.Return, color="#B5473A", lw=2, label="Efficient frontier (optimiser)")
    for w, lab, m in ((w_ms, "Max Sharpe", "*"), (w_mv, "Min volatility", "D")):
        r, v, _ = stats(w, mu, cov); ax.scatter(v, r, marker=m, s=170, c="k", zorder=5, label=lab)
    for t in mu.index:
        ax.annotate(t, (np.sqrt(cov.loc[t, t]), mu[t]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.scatter(np.sqrt(np.diag(cov)), mu, c="white", edgecolors="k", s=40, zorder=4)
    ax.set(title=f"Efficient frontier: {len(cloud):,} random portfolios vs optimiser",
           xlabel="Annual volatility", ylabel="Annual return (arithmetic)")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.legend(loc="upper left")
    if note: fig.text(0.01, 0.01, note, fontsize=7, color="#5D6675")
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(path); plt.close(fig)


def run(prices, rf, label="", synthetic=False):
    os.makedirs(OUT, exist_ok=True)
    mu, cov = annualise(daily_returns(prices))
    cloud = random_portfolios(mu, cov, rf); front = frontier(mu, cov)
    w_ms, w_mv = max_sharpe(mu, cov, rf), min_vol(mu, cov)
    note = ("SYNTHETIC DATA, NOT REAL. " if synthetic else "") + label + " In-sample. Educational, not investment advice."
    plot(mu, cov, cloud, front, w_ms, w_mv, note=note)
    best = cloud.loc[cloud.Sharpe.idxmax()]
    ew = np.full(len(mu), 1 / len(mu))
    res = {"best_random": (best.Return, best.Vol, best.Sharpe),
           "max_sharpe": stats(w_ms, mu, cov, rf), "min_vol": stats(w_mv, mu, cov, rf),
           "equal_weight": stats(ew, mu, cov, rf),
           "w_max_sharpe": pd.Series(w_ms, index=mu.index), "w_min_vol": pd.Series(w_mv, index=mu.index),
           "min_single_vol": float(np.sqrt(np.diag(cov)).min())}
    w_oos, oos, meta = out_of_sample(prices, rf)
    res.update(w_oos=w_oos, oos=oos, oos_meta=meta)
    return res


def report(res):
    lines = []
    for k, name in (("best_random", "Best of 20,000 random portfolios"), ("max_sharpe", "Optimiser max Sharpe"),
                    ("min_vol", "Optimiser min volatility"), ("equal_weight", "Equal weight")):
        r, v, s = res[k]; lines.append(f"{name}: Sharpe {s:.3f}, return {r:.1%}, vol {v:.1%}")
        if k in ("max_sharpe", "min_vol"):
            w = res["w_" + k]; lines.append("   weights: " + ", ".join(f"{t} {x:.0%}" for t, x in w.items() if x > 0.005))
    m = res["oos_meta"]
    lines.append(f"\nOut of sample: trained {m['train'][0]} to {m['train'][1]} ({m['train'][2]} days), "
                 f"tested {m['test'][0]} to {m['test'][1]} ({m['test'][2]} days)")
    lines.append("   trained weights: " + ", ".join(f"{t} {x:.0%}" for t, x in res["w_oos"].items() if x > 0.005))
    lines.append(res["oos"].to_string(float_format=lambda x: f"{x:.3f}"))
    return "\n".join(lines)


if __name__ == "__main__":
    offline = "--offline" in sys.argv; tickers = [a for a in sys.argv[1:] if not a.startswith("--")]
    if offline:
        px, rf, label = synthetic_prices(), RF, "Invented prices."
    else:
        px = fetch_live(tickers); rf, _ = fetch_tbill(); label = f"Yahoo Finance; risk-free {rf:.2%} (FRED DTB3 average)."
    print(report(run(px, rf, label, synthetic=offline)))
