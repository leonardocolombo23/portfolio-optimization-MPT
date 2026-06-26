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