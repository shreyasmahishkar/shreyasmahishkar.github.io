# Quant Finance Projects in Python

Three projects on how risk is measured: rank assets by risk-adjusted return, build the best portfolio from them, and simulate the future as a range instead of a single number. Every number below comes from `results.json`, written by one command on live data.

**Data:** Yahoo Finance adjusted daily closes, 2021-12-21 to 2026-12-21 (1,255 trading days), pulled 2026-12-22. **Risk-free rate:** 3.96%, the average FRED 3-month Treasury bill rate (DTB3) over the same window.
**Assets:** SPY (S&P 500), AGG (US bonds), NVDA (high-growth tech), JPM (bank), KO (defensive staple), GLD (gold).
**Tests:** `pytest tests -q`, 23 passing, all on hand-worked numbers or invented data.

*Educational project, not investment advice.*

## 1. Sharpe Ratio Dashboard
**Question:** which of the six earned the most return per unit of risk?
**Method:** daily returns; compound annual return, annualised volatility, Sharpe, Sortino, max drawdown and Calmar as pure, unit-tested functions; scorecard ranked by Sharpe; Excel export.

| | Ann. return | Ann. vol | Sharpe | Sortino | Max drawdown | Calmar |
|---|---|---|---|---|---|---|
| NVDA | 37.6% | 54.1% | 0.78 | 1.22 | -63.7% | 0.59 |
| JPM | 17.4% | 24.5% | 0.61 | 0.88 | -37.9% | 0.46 |
| GLD | 14.8% | 19.6% | 0.60 | 0.83 | -34.9% | 0.42 |
| KO | 13.2% | 16.7% | 0.59 | 0.87 | -17.3% | 0.77 |
| SPY | 11.1% | 17.6% | 0.46 | 0.66 | -24.5% | 0.45 |
| AGG | -0.2% | 6.2% | -0.64 | -0.88 | -16.8% | -0.01 |

**Result:** NVDA ranked first on return and on Sharpe, but holding it meant sitting through a 64% fall. KO earned 13.2% a year with a worst drop of 17%, the best Calmar of the six. The S&P 500 ranked fifth. With five years of data the standard error of an annual Sharpe is about 0.45, so the top four cannot really be told apart.
**Limitations:** one five-year window; Sharpe assumes risk is symmetric; six assets chosen by hand.

![Risk vs return](01_sharpe_dashboard/outputs/risk_return_and_sharpe.png)

## 2. Efficient Frontier Optimizer
**Question:** what is the best long-only mix of the six, and does it beat equal weight on data it never saw?
**Method:** 20,000 random portfolios scored in one vectorised step; SciPy SLSQP for max Sharpe, minimum volatility and the frontier curve. Added an out-of-sample test: optimise on the first 60% of days, hold the weights on the last 40%.

**In sample (full five years):** max Sharpe 1.14 with KO 42%, GLD 30%, NVDA 15%, JPM 12%, against 0.92 for equal weight. The best of 20,000 random portfolios reached 1.12.
**Out of sample:** trained on 2021-12-22 to 2024-12-18, the optimiser chose GLD 57%, NVDA 27%, JPM 16%. Over 2024-12-19 to 2026-12-21 that mix returned more than equal weight (19.1% against 16.3% a year, arithmetic) but with far more risk (23.4% against 14.8% volatility), so its Sharpe was 0.65 against 0.84 and its worst drawdown -28% against -16%. **The optimiser lost to equal weight out of sample.** It loaded up on what had worked in the training window.
**Limitations:** historical means as expected returns; sample covariance; daily rebalancing with no trading costs; one train/test split.

![Efficient frontier](02_efficient_frontier/outputs/efficient_frontier.png)

## 3. Monte Carlo Price Simulator
**Question:** what range of prices could JPM reach in a year?
**Method:** Geometric Brownian Motion with drift and volatility estimated from five years of JPM log returns; 10,000 one-year paths in one vectorised array, seed 42; 5th, 50th and 95th percentile bands. Added 95% value at risk and expected shortfall, and a drift sensitivity.

**Result:** from $305.93 on 2026-12-21, the middle 90% of simulated prices a year out runs from $240 to $540, with a median of $359. A 25% chance of ending below today's price and a 6% chance of falling 20% or more. One-year 95% value at risk is $65.61 a share and expected shortfall $86.46.
**The centre is shaky:** estimated drift is 19.0% a year with a standard error of 11.0%; volatility is 24.5%. With the same volatility and zero drift, the chance of ending below today rises to 55%, and the chance of a 20%+ fall to 21%. The width of the band is trustworthy; its centre is not.
**Limitations:** constant volatility, normal shocks, no jumps around earnings or news; drift taken from one five-year window.

![Monte Carlo bands](03_monte_carlo/outputs/monte_carlo_bands.png)

## Run it
```
pip install -r requirements.txt
pytest tests -q
python run_all.py                                  # live data, writes results.json and every chart
python 01_sharpe_dashboard/dashboard.py --offline  # invented data, for checking the setup only
```

Built on the public "3 Quant Finance Projects" build guide by nishantaqc, then run on live data and extended with a FRED risk-free rate, an out-of-sample test, value at risk, expected shortfall and a drift sensitivity.
