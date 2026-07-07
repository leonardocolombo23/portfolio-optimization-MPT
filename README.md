# Portfolio Optimization using Markowitz Modern Portfolio Theory

This project implements Harry Markowitz's Modern Portfolio Theory (MPT) in Python, 
applied to a real portfolio of 10 ETFs listed on Borsa Italiana and Xetra.

## Overview

The goal is to construct an optimal portfolio by analyzing the risk-return tradeoff 
across different asset allocations. The project replicates and extends the analysis 
originally conducted in my Bachelor's thesis in Economics of Banks, Insurance and 
Financial Intermediaries at Università degli Studi di Milano-Bicocca (110/110 cum laude).

## Efficient Frontier

![Efficient Frontier](efficient_frontier.png)

The chart shows:
- **Random Portfolios** — 10,000 Monte Carlo simulated portfolios colored by Sharpe Ratio
- **Efficient Frontier** — the optimal risk-return boundary calculated via scipy optimization
- **Max Sharpe Ratio Portfolio** — the portfolio with the best risk-adjusted return
- **Min Variance Portfolio** — the portfolio with the lowest possible volatility

## ETFs

| ETF | Ticker | Asset Class |
|-----|--------|-------------|
| Amundi Index J.P. Morgan GBI Global Govies EUR Hedged | GOVH.MI | Government Bonds |
| Amundi EUR Corporate Bond | ETFCRP.MI | Corporate Bonds |
| WisdomTree AT1 CoCo Bond EUR Hedged | COBO.MI | AT1 Bonds |
| Amundi Global Emerging Bond EUR Hedged | EMBE.MI | Emerging Market Bonds |
| Amundi MSCI World | CW8.MI | Global Equity |
| Amundi Stoxx Europe 600 | EXW1.DE | European Equity |
| Amundi ETF DAX | CG1.MI | German Equity |
| Amundi MSCI China ESG | CINA.MI | China Equity |
| WisdomTree Physical Gold EUR Hedged | GBSE.MI | Commodities |
| WisdomTree Physical Bitcoin | BTCE.DE | Crypto |
| WisdomTree Short USD Long EUR | USEU.MI | Currency |

> Note: WisdomTree Short USD Long EUR (USEU.MI) was excluded from the optimization 
> due to its directional currency exposure producing negative returns over the period.

## Methodology

### 1. Data Collection
Historical daily prices downloaded via `yfinance` (July 2021 — December 2025), 
converted to monthly returns.

### 2. Monte Carlo Simulation
10,000 random portfolios generated with random weights summing to 1 (no short selling), 
each evaluated by annualized return, volatility and Sharpe Ratio.

### 3. Portfolio Optimization
Two optimal portfolios identified using `scipy.optimize.minimize` (SLSQP method):
- **Maximum Sharpe Ratio** — maximizes risk-adjusted return (risk-free rate: 2%)
- **Minimum Variance** — minimizes portfolio volatility

### 4. Efficient Frontier
100 optimal portfolios calculated across a range of target returns, 
tracing the efficient frontier line.

## Tech Stack

- `Python 3.13`
- `yfinance` — market data
- `pandas` — data manipulation
- `numpy` — numerical computation
- `scipy` — portfolio optimization
- `matplotlib` — visualization

## Author

**Leonardo Colombo**  
BSc Economics of Banks, Insurance and Financial Intermediaries — Università degli Studi di Milano-Bicocca (110/110 cum laude)  
MSc Economics and Finance — Università degli Studi di Milano-Bicocca