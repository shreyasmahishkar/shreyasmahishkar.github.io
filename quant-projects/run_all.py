"""Run all three projects on live data with one fixed configuration, then write results.json
(every number quoted on the portfolio site comes from this file).
Usage: python run_all.py"""
import json, os, sys, datetime as dt
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("01_sharpe_dashboard", "02_efficient_frontier", "03_monte_carlo")]
import common as C, dashboard as D, frontier as FR, gbm as G

TICKERS = ["SPY", "AGG", "NVDA", "JPM", "KO", "GLD"]   # market, bonds, high-growth tech, bank, defensive staple, gold
MC_TICKER = "JPM"

px = C.fetch_live(TICKERS)
rf_avg, rf_last = C.fetch_tbill()
pulled = dt.date.today().isoformat()
period = f"{px.index[0].date()} to {px.index[-1].date()}"
src = f"Yahoo Finance adjusted closes, pulled {pulled}; risk-free {rf_avg:.2%} = average FRED 3-month T-bill over the window."
print(f"{len(px)} trading days, {period}. Risk-free {rf_avg:.2%} (latest {rf_last:.2%}).\n{px.tail(3)}\n")

card = D.run(px, rf_avg, src)
fr = FR.run(px, rf_avg, src)
mc = G.run(px[MC_TICKER], MC_TICKER, f"Yahoo Finance adjusted closes, {period}.")

out = {
    "tickers": TICKERS, "period": period, "trading_days": len(px), "pulled": pulled,
    "risk_free_avg": rf_avg, "risk_free_latest": rf_last,
    "scorecard": {t: {k: float(v) for k, v in row.items()} for t, row in card.iterrows()},
    "frontier": {k: dict(zip(("return", "vol", "sharpe"), map(float, fr[k])))
                 for k in ("best_random", "max_sharpe", "min_vol", "equal_weight")},
    "w_max_sharpe": fr["w_max_sharpe"].round(4).to_dict(), "w_min_vol": fr["w_min_vol"].round(4).to_dict(),
    "min_single_vol": fr["min_single_vol"],
    "oos": {k: {c: float(v) for c, v in row.items()} for k, row in fr["oos"].iterrows()},
    "oos_meta": {k: [str(v[0]), str(v[1]), v[2]] for k, v in fr["oos_meta"].items()},
    "w_oos": fr["w_oos"].round(4).to_dict(),
    "monte_carlo": {"ticker": MC_TICKER, "mu": mc["mu"], "sigma": mc["sigma"], "s0": mc["s0"],
                    "drift_se": mc["drift_se"], "years": mc["years"], "last_date": str(mc["last_date"]),
                    "summary": {k: float(v) for k, v in mc["summary"].items()},
                    "sensitivity": {d: {k: float(v) for k, v in row.items()} for d, row in mc["sensitivity"].iterrows()}},
}
json.dump(out, open(os.path.join(ROOT, "results.json"), "w"), indent=2)
print(card.to_string(float_format=lambda x: f"{x:.3f}"), "\n")
print(FR.report(fr), "\n")
print(json.dumps(out["monte_carlo"], indent=2))
