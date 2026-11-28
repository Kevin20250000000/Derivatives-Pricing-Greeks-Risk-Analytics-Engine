# Derivatives Pricing & Greeks Risk Analytics Engine

A production-style derivatives risk platform for **options pricing, Greeks analytics, delta hedging, and model validation**. The engine integrates Black-Scholes, Heston stochastic volatility, and Monte Carlo simulation into a single quantitative risk pipeline with SR 11-7 style model governance.

---

## 📌 Project Overview

1. **Pricing Models**: Black-Scholes closed-form, Heston COS method, and Monte Carlo simulation.
2. **Greeks Analytics**: Delta, Gamma, Vega, Theta, Rho via closed-form, pathwise MC, and finite difference.
3. **Delta Hedging**: Dynamic hedging simulation with transaction cost analysis across multiple rebalancing frequencies.
4. **Risk Analytics**: Portfolio stress testing (spot, volatility, rate shocks) and historical VaR backtesting.
5. **Model Validation**: Heston calibration, BS benchmark comparison, market price validation (RMSE, MAE, bid-ask pass rate).
6. **Documentation**: SR 11-7 aligned model risk documentation.

---

## 📊 Key Results

| Metric | Value |
| :--- | ---: |
| **Heston vs BS Accuracy** | Within 0.005% (zero vol-of-vol limit) |
| **Delta Hedge P&L Reduction** | −96% (daily rebalancing, 10bp costs) |
| **Unhedged P&L Volatility** | 9.57 |
| **Hedged P&L Volatility (daily)** | 0.41 |

### Key Finding
Daily delta hedging reduced portfolio P&L volatility by **96%** (from 9.57 to 0.41) even after accounting for 10bp transaction costs, demonstrating effective tail risk mitigation. The Heston model validated within **0.005%** of Black-Scholes in the zero vol-of-vol limit, confirming implementation correctness.

### Hedging Frequency Comparison

| Rebalancing | P&L Std Dev | Reduction |
| :--- | ---: | ---: |
| **Unhedged** | 9.57 | — |
| **Every 21 days** | 1.39 | −85% |
| **Every 5 days** | 0.71 | −93% |
| **Every 1 day** | 0.41 | −96% |

---

## 📸 Screenshots

### Volatility Surface
![Volatility Surface](https://github.com/user-attachments/assets/c684659d-6239-4870-b032-a05309c6d6dc)

### Option Greeks vs Strike
![Greeks Term Structure](https://github.com/user-attachments/assets/93060b82-99cf-4aba-b4f0-f4b09ef3ec7c)

### Delta Hedge P&L Analysis
![Delta Hedge P&L](https://github.com/user-attachments/assets/3cbb8693-021f-4029-96c1-a71fdf43c3b5)

### VaR Backtesting Report
![VaR Backtest](https://github.com/user-attachments/assets/6dddfa91-bf60-4fbc-b3e0-065377af8c1f)

### Stress Testing
![Stress Test](https://github.com/user-attachments/assets/76f30389-8b87-47cb-927d-f45cadc6bebb)

### Model Validation: BS vs Heston vs Calibrated Heston
![Model Benchmark](https://github.com/user-attachments/assets/3d7eac00-f9a2-469d-bcba-676799930093)

---

## 🚀 How to Run

```bash
pip install numpy pandas scipy matplotlib streamlit fastapi
python derivatives_risk_analytics_engine.py
```

---

## 🛠 Tech Stack
* **Python 3.8+**
* **NumPy / SciPy** — Pricing, Monte Carlo, optimization, statistical testing
* **Pandas** — Data pipeline, position management
* **Matplotlib** — Risk visualization
* **Streamlit** — Interactive dashboard
* **FastAPI** — REST API risk service

---

## 📋 Regulatory Compliance
* **SR 11-7** (Federal Reserve) — Model Risk Management guidance
* **Basel Framework** — Market risk backtesting standards
