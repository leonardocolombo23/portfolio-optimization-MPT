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

# 5. EFFICIENT FRONTIER OPTIMIZATION

num_assets = len(mean_returns)

def portfolio_performance(weights, mean_returns, cov_matrix):
    returns = np.dot(mean_returns, weights) * 12
    std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix * 12, weights)))
    return returns, std

def negative_sharpe(weights, mean_returns, cov_matrix, risk_free_rate=0.02):
    portfolio_return, portfolio_std = portfolio_performance(weights, mean_returns, cov_matrix)
    return -(portfolio_return - risk_free_rate) / portfolio_std

def portfolio_volatility(weights, mean_returns, cov_matrix):
    return portfolio_performance(weights, mean_returns, cov_matrix)[1]

# Constraints: weights sum to 1
constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
# Max 30% per asset, excluding Short USD/EUR
bounds = []
for name in mean_returns.index:
    if name == 'WisdomTree Short USD Long EUR':
        bounds.append((0, 0))  # excluded
    else:
        bounds.append((0, 0.30))
bounds = tuple(bounds)
# Initial guess: equal weights
init_guess = num_assets * [1. / num_assets]

# A) MAXIMUM SHARPE RATIO PORTFOLIO
max_sharpe_result = minimize(negative_sharpe, init_guess,
                               args=(mean_returns, cov_matrix),
                               method='SLSQP', bounds=bounds, constraints=constraints)

max_sharpe_weights = max_sharpe_result.x
max_sharpe_return, max_sharpe_std = portfolio_performance(max_sharpe_weights, mean_returns, cov_matrix)

# B) MINIMUM VARIANCE PORTFOLIO
min_var_result = minimize(portfolio_volatility, init_guess,
                            args=(mean_returns, cov_matrix),
                            method='SLSQP', bounds=bounds, constraints=constraints)

min_var_weights = min_var_result.x
min_var_return, min_var_std = portfolio_performance(min_var_weights, mean_returns, cov_matrix)

# 6. EFFICIENT FRONTIER LINE
frontier_returns = []
frontier_volatilities = []

# Range of target returns between min variance and max return
target_returns = np.linspace(min_var_return, max_sharpe_return * 1.2, 100)

for target in target_returns:
    constraints = (
        {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
        {'type': 'eq', 'fun': lambda x, t=target: portfolio_performance(x, mean_returns, cov_matrix)[0] - t}
    )
    result = minimize(portfolio_volatility, init_guess,
                      args=(mean_returns, cov_matrix),
                      method='SLSQP', bounds=bounds, constraints=constraints)
    if result.success:
        frontier_returns.append(target)
        frontier_volatilities.append(result.fun)

# 7. FINAL PLOT - Monte Carlo + Efficient Frontier + Key Portfolios
plt.figure(figsize=(12, 8))

# Monte Carlo cloud
plt.scatter(results[1, :], results[0, :], c=results[2, :], cmap='viridis', alpha=0.4, s=5, label='Random Portfolios')
plt.colorbar(label='Sharpe Ratio')

# Efficient frontier line
plt.plot(frontier_volatilities, frontier_returns, 'r-', linewidth=2, label='Efficient Frontier')

# Maximum Sharpe Ratio portfolio
plt.scatter(max_sharpe_std, max_sharpe_return, marker='*', color='red', s=500, label='Max Sharpe Ratio')

# Minimum Variance portfolio
plt.scatter(min_var_std, min_var_return, marker='*', color='blue', s=500, label='Min Variance')

plt.xlabel('Annual Volatility')
plt.ylabel('Annual Return')
plt.title('Efficient Frontier - Markowitz Portfolio Optimization')
plt.legend(labelspacing=0.8)
plt.savefig('efficient_frontier.png', dpi=150, bbox_inches='tight')
plt.show()