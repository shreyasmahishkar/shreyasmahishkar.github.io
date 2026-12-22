"""Project 1: Sharpe Ratio Dashboard.
Usage: python dashboard.py SPY AGG NVDA JPM KO GLD   (or: python dashboard.py --offline)"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from common import fetch_live, fetch_tbill, synthetic_prices, apply_style
from metrics import scorecard, daily_returns, equity_curve, drawdown_series

OUT = os.path.join(HERE, "outputs")


def charts(prices, card, outdir=OUT, note=""):
    apply_style()
    r = daily_returns(prices); eq = equity_curve(r); dd = drawdown_series(r)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for c in eq: ax[0].plot(eq.index, eq[c], lw=1.2, label=c)
    ax[0].set(title="Growth of $1", ylabel="Multiple of start"); ax[0].legend(fontsize=8, ncol=2)
    for c in dd: ax[1].plot(dd.index, dd[c], lw=1, label=c)
    ax[1].set(title="Drawdown from previous peak", ylabel="Drawdown")
    ax[1].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    if note: fig.text(0.01, 0.01, note, fontsize=7, color="#5D6675")
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{outdir}/equity_and_drawdown.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].scatter(card["Ann. vol"], card["Ann. return"], s=60, color="#1B3A5C")
    for t, row in card.iterrows():
        # put the label on the left when another asset sits just to the right, so labels don't collide
        crowded = ((card["Ann. vol"] > row["Ann. vol"]) & (card["Ann. vol"] - row["Ann. vol"] < 0.04)
                   & ((card["Ann. return"] - row["Ann. return"]).abs() < 0.03)).any()
        ax[0].annotate(t, (row["Ann. vol"], row["Ann. return"]), xytext=(-8, 4) if crowded else (5, 4),
                       textcoords="offset points", ha="right" if crowded else "left")
    ax[0].set(title="Risk vs return", xlabel="Annual volatility", ylabel="Annual return (compound)")
    ax[0].xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); ax[0].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    order = card["Sharpe"].sort_values()
    ax[1].barh(order.index, order.values, color="#B08A3E"); ax[1].set(title="Sharpe ratio (ranked)", xlabel="Sharpe")
    if note: fig.text(0.01, 0.01, note, fontsize=7, color="#5D6675")
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{outdir}/risk_return_and_sharpe.png"); plt.close(fig)


def export(card, prices, path=os.path.join(OUT, "scorecard.xlsx"), meta=None):
    with pd.ExcelWriter(path) as w:
        card.round(4).to_excel(w, sheet_name="Scorecard")
        if meta: pd.Series(meta, name="Value").to_frame().to_excel(w, sheet_name="Assumptions")
        daily_returns(prices).round(6).to_excel(w, sheet_name="Daily returns")


def run(prices, rf, label, synthetic=False):
    os.makedirs(OUT, exist_ok=True)
    card = scorecard(prices, rf)
    note = ("SYNTHETIC DATA, NOT REAL. " if synthetic else "") + label + " Educational, not investment advice."
    charts(prices, card, note=note)
    meta = {"Period": f"{prices.index[0].date()} to {prices.index[-1].date()}", "Trading days": len(prices),
            "Risk-free rate (annual)": round(rf, 5), "Source": label, "Return type": "compound annual (CAGR)"}
    export(card, prices, meta=meta)
    return card


if __name__ == "__main__":
    offline = "--offline" in sys.argv
    tickers = [a for a in sys.argv[1:] if not a.startswith("--")]
    if offline:
        prices, rf, label = synthetic_prices(), 0.04, "Invented prices, risk-free 4.0% placeholder."
    else:
        prices = fetch_live(tickers); rf, _ = fetch_tbill()
        label = f"Yahoo Finance adjusted closes; risk-free = average FRED 3-month T-bill {rf:.2%}."
    card = run(prices, rf, label, synthetic=offline)
    pd.options.display.float_format = "{:.3f}".format
    print(f"Period {prices.index[0].date()} to {prices.index[-1].date()}, risk-free {rf:.2%}\n")
    print(card.to_string())
