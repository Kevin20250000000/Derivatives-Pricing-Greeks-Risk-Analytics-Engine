# Option Greeks Risk Engine
### Production-Style Derivatives Risk Analytics Platform

A production-style derivatives risk engine built in Python for pricing, risk analytics, model validation, and market risk management.

The project integrates **Black-Scholes**, **Heston**, **Monte Carlo Simulation**, **Greeks Analytics**, **Delta Hedging**, **VaR Backtesting**, **Stress Testing**, **Market Validation**, and **SR 11-7 style model governance** into a single quantitative risk platform.

---

## Project Highlights

✔ Black-Scholes Pricing Engine

✔ Heston Stochastic Volatility Model

✔ Monte Carlo Pricing Engine

✔ Full Greeks Analytics
- Delta
- Gamma
- Vega
- Theta
- Rho

✔ Dynamic Delta Hedging Simulation

✔ Portfolio Stress Testing

✔ Historical VaR Backtesting

✔ Market Price Validation

✔ Heston Model Calibration

✔ SQL Risk Data Pipeline

✔ Streamlit Dashboard

✔ FastAPI Risk Service

✔ SR 11-7 Style Model Documentation

---

## System Architecture

```
Market Data
      │
      ▼
SQL / CSV Pipeline
      │
      ▼
Pricing Models
──────────────────────────
Black-Scholes
Heston
Monte Carlo
──────────────────────────
      │
      ▼
Greeks Analytics
      │
      ▼
Portfolio Risk Engine
      │
      ├───────────────┐
      ▼               ▼
Stress Testing     Delta Hedging
      │               │
      └───────────────┘
              │
              ▼
Model Validation
(Kupiec / Christoffersen /
Traffic Light)

              │
              ▼
Reports / Dashboard / API
```

---

## Quantitative Models

## Pricing Models

- Black-Scholes
- Heston COS Method
- Monte Carlo Simulation

---

## Greeks

The engine calculates:

- Delta
- Gamma
- Vega
- Theta
- Rho

using

- Closed-form solutions
- Pathwise Monte Carlo estimators
- Finite Difference methods

---

## Risk Analytics

The platform includes

- Portfolio Greeks Aggregation
- Delta Hedging Simulation
- Scenario Analysis
- Interest Rate Shock
- Volatility Shock
- Stress Testing

---

## Market Validation

Model outputs are benchmarked against market prices using

- RMSE
- MAE
- Pricing Bias
- Bid-Ask Pass Rate

The Heston model can be calibrated to synthetic market option chains.

---

## VaR Backtesting

Historical VaR validation includes

- Kupiec Proportion of Failures Test
- Christoffersen Conditional Coverage Test
- Basel Traffic Light Test

---

## Data Engineering

Integrated SQL/Python ETL pipeline

- SQLAlchemy
- Pandas
- CSV Export
- Automated Reporting

---

## Dashboard

Interactive dashboard built with

- Streamlit

Features

- Greeks Report
- Portfolio Risk
- Stress Testing
- Pricing Comparison

---

## API

REST API implemented using

- FastAPI

Supports

- Pricing
- Greeks
- Risk Reports

---

## Technologies

Python

NumPy

Pandas

SciPy

SQLAlchemy

Matplotlib

FastAPI

Streamlit

Concurrent Futures

---

## Repository Structure

```
Option-Greeks-Risk-Engine/

│

├── option_greeks_engine.py

├── README.md

├── requirements.txt

├── screenshots/

│      dashboard.png

│      stress_test.png

│      validation.png

│

└── docs/

       SR11-7_Model_Documentation.pdf
```

---

## Sample Output

## Greeks Report

| Trade | Delta | Gamma | Vega | Theta | Rho |
|-------|-------|--------|-------|--------|------|
| CALL100 | ... | ... | ... | ... | ... |

---

## Stress Testing

| Scenario | Portfolio PnL |
|----------|---------------|
| Rate +200bp | ... |
| Vol Spike | ... |
| Parallel Shift | ... |

---

## Validation

- Kupiec Test

- Christoffersen Test

- Basel Traffic Light

---

## Screenshots

* VOLATILITY SURFACE 
<img width="1988" height="1483" alt="fig1_vol_surface" src="https://github.com/user-attachments/assets/c684659d-6239-4870-b032-a05309c6d6dc" />

* OPTION GREEKS vs STRIKE
<img width="2501" height="1615" alt="fig2_greeks_term_structure" src="https://github.com/user-attachments/assets/93060b82-99cf-4aba-b4f0-f4b09ef3ec7c" />


* Dashboard 

* DELTA HEDGE P&L ANALYSIS
<img width="2501" height="1089" alt="fig3_delta_hedge_pnl" src="https://github.com/user-attachments/assets/3cbb8693-021f-4029-96c1-a71fdf43c3b5" />

* VaR BACKTESTING REPORT
<img width="2501" height="1966" alt="fig4_var_backtest" src="https://github.com/user-attachments/assets/6dddfa91-bf60-4fbc-b3e0-065377af8c1f" />


* ENHANCED STRESS TESTING
<img width="2501" height="1644" alt="fig5_stress_test" src="https://github.com/user-attachments/assets/76f30389-8b87-47cb-927d-f45cadc6bebb" />

* MODEL VALIDATION REPORT BS vs Heston vs Calibrated Heston | SR
<img width="2501" height="1615" alt="fig6_model_benchmark" src="https://github.com/user-attachments/assets/3d7eac00-f9a2-469d-bcba-676799930093" />



## Applications

This project demonstrates practical experience in

- Quantitative Risk Management
- Market Risk
- Model Validation
- Derivatives Pricing
- Greeks Analytics
- Model Governance
- Risk Reporting

---

## Future Enhancements

- SABR Model

- Local Volatility

- American Option Pricing

- CVA / DVA

- XVA Analytics

- GPU Monte Carlo

- Multi-Asset Portfolio Support

---




## Professional Summary

Designed and implemented a production-style derivatives risk platform covering option pricing, Greeks analytics, Monte Carlo simulation, stochastic volatility modeling, portfolio stress testing, market validation, VaR backtesting, and SR 11-7 style model governance.

The project demonstrates practical quantitative risk engineering skills commonly required in Market Risk, Quantitative Risk, Model Validation, and Front Office Quant roles.
