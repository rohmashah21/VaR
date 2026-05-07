import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm

print("\n" + "=" * 50)
print("3 METHODS VAR CALCULATOR")
print("Built by: [Rohma]")
print("=" * 50)

spy = yf.download("SPY", start="2023-01-01", end="2026-04-18", auto_adjust=False)
bnd = yf.download("BND", start="2023-01-01", end="2026-04-18", auto_adjust=False)

spy_returns = spy['Close'].pct_change().dropna()
bnd_returns = bnd['Close'].pct_change().dropna()

print(f"Loaded {len(spy_returns)} days of data")

portfolio_value = 100000
weight_spy = 0.6
weight_bnd = 0.4
days = 20
confidence = 0.99

print(f"\nPortfolio: ${portfolio_value:,}")
print(f"SPY: {weight_spy*100}% | BND: {weight_bnd*100}%")
print(f"Days: {days} | Confidence: {confidence*100}%")

# METHOD 1: PARAMETRIC VAR
print("\n" + "-" * 40)
print("METHOD 1: Parametric VaR")
print("-" * 40)

mean_spy = spy_returns.mean().item() * 252
std_spy = spy_returns.std().item() * np.sqrt(252)
mean_bnd = bnd_returns.mean().item() * 252
std_bnd = bnd_returns.std().item() * np.sqrt(252)
correlation = spy_returns.iloc[:, 0].corr(bnd_returns.iloc[:, 0])

port_return = (weight_spy * mean_spy + weight_bnd * mean_bnd)
port_std = np.sqrt(weight_spy**2 * std_spy**2 + weight_bnd**2 * std_bnd**2+2 * weight_spy * weight_bnd * correlation * std_spy * std_bnd)

z_score = norm.ppf(confidence)
parametric_var = portfolio_value * port_std * z_score * np.sqrt(days/252)

print(f"Parametric VaR: ${parametric_var:,.2f}")

# METHOD 2: MONTE CARLO VAR
print("\n" + "-" * 40)
print("METHOD 2: Monte Carlo VaR")
print("-" * 40)

n_simulations = 10000
simulated_returns = np.random.normal(port_return/252, port_std/np.sqrt(252),(n_simulations, days)).sum(axis=1)
simulated_pnl = portfolio_value * simulated_returns
monte_carlo_var = np.percentile(simulated_pnl, (1-confidence)*100)

print(f"Monte Carlo VaR: ${abs(monte_carlo_var):,.2f}")

# METHOD 3: HISTORICAL VAR
print("\n" + "-" * 40)
print("METHOD 3: Historical VaR (Excel Method)")
print("-" * 40)

daily_pnl = portfolio_value * (weight_spy * spy_returns.iloc[:, 0] + weight_bnd * bnd_returns.iloc[:, 0])

daily_pnl = daily_pnl.dropna()

historical_var = np.percentile(daily_pnl, (1-confidence)*100)

print(f"Number of historical days: {len(daily_pnl)}")
print(f"Historical VaR: ${abs(historical_var):,.2f}")
print(f"""
Interpretation:
You are {confidence*100}% confident that you will not lose
more than ${abs(monte_carlo_var):,.0f} over the next {days} days.""")