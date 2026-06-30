import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# 1. DATA DOWNLOAD
tickers = {
    'Amundi Index J.P. Morgan GBI Global Govies UCITS ETF DR - EUR HEDGED': 'GOVH.MI',
    'Amundi EUR Corporate Bond UCITS ETF Acc': 'ETFCRP.MI',
    'WisdomTree AT1 CoCo Bond UCITS ETF - EUR Hedged': 'COBO.MI',
    'Amundi Global Emerging Bond Markit iBoxx UCITS ETF EUR Hedged Dist': 'EMBE.MI',
    'Amundi MSCI World UCITS ETF - EUR©': 'CW8.MI',
    'Amundi Stoxx Europe 600 UCITS ETF Acc': 'EXW1.DE',
    'Amundi ETF DAX UCITS ETF DR': 'CG1.MI',
    'Amundi MSCI China ESG Leaders Extra UCITS ETF Acc': 'CINA.MI',
    'WisdomTree Physical Gold - EUR Daily Hedged': 'GBSE.MI',
    'WisdomTree Physical Bitcoin': 'BTCE.DE',
    'WisdomTree Short USD Long EUR': 'USEU.MI'
}

# Daily prices download
data = yf.download(list(tickers.values()), start='2021-07-01', end='2025-12-31')['Close']
data.columns = list(tickers.keys())

# 2. DAILY TO MONTHLY RETURNS
monthly_prices = data.ffill().resample('ME').last()
monthly_returns = monthly_prices.pct_change().dropna()

# 3. EXPECTED RETURNS AND COVARIANCE MATRIX
mean_returns = monthly_returns.mean()
cov_matrix = monthly_returns.cov()

# 4. PORTFOLIO SIMULATION - MONTE CARLO METHOD
num_portfolios = 10000
results = np.zeros((3, num_portfolios))
weights_record = []

for i in range(num_portfolios):
    # Random weights
    weights = np.random.random(len(mean_returns))
    weights /= np.sum(weights)
    weights_record.append(weights)

    # Annualized return and volatility
    portfolio_return = np.dot(mean_returns, weights) * 12
    portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix * 12, weights)))

    # Sharpe ratio (risk_free rate 2%)
    results[0, i] = portfolio_return
    results[1, i] = portfolio_volatility
    results[2, i] = (portfolio_return - 0.02) / portfolio_volatility

# 5. PLOT
plt.figure(figsize=(12, 8))
plt.scatter(results[1, :], results[0, :], c=results[2, :], cmap='viridis', alpha=0.5, s=5)
plt.colorbar(label='Sharpe Ratio')
plt.xlabel('Annual Volatility')
plt.ylabel('Annual Return')
plt.title('Efficient Frontier - Markowitz Portfolio Optimization')
plt.show()