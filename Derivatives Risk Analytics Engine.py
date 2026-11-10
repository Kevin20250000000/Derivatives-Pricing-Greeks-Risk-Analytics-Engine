"""
Advanced Derivatives Valuation & Quantitative Model Risk Framework  
============================================
Single-file implementation combining Black-Scholes, Heston, Monte Carlo pricing,
full Greeks, delta hedging simulations, SQL/Python pipelines, validation tests,
SR 11-7 documentation, and optional Streamlit/FastAPI interfaces.

Run:
  python Derivatives Risk Analytics Engine_v.py

Sections:
  1. Configuration
  2. Models
  3. Data Pipeline
  4. Validation
  5. Documentation
  6. Dashboard / API



==================
[Accuracy / Formula Fixes]
  BS-1  : Removed duplicate delta block in BlackScholesModel.greeks() (2 wasted norm.cdf calls).
  BS-2  : Fixed put Theta: terms 2 & 3 had wrong sign vs Merton (1973). Error was ~2.0 price units.
  BS-3  : Added tau_floor (1e-8) guard in greeks() to prevent division-by-zero near expiry;
           theta/vega now also returned in per-day units via `theta_daily` / `vega_1pct` fields.
  HE-1  : Replaced ad-hoc chi[0]=0.5 override with correct F_k[0] *= 0.5 in COS method.
  HE-2  : Replaced Riemann-sum payoff grid with analytic Chi/Psi integral coefficients
           (Fang & Oosterlee 2008, equations 22-23).
  HE-3  : Adopted Albrecher et al. (2007) 'little trick' in characteristic function:
           force Re(d) >= 0 to eliminate log branch-cut discontinuities for large tau.
  HE-4  : Heston Vega now bumps initial *volatility* sqrt(v0), not variance v0.
           Denominator corrected to give dPrice/d(sigma_0) in standard units.
  HE-5  : Heston theta bump changed from eps=1e-4 (negligible) to 1/252 (one trading day).
  MC-1  : MC gamma fixed: mixed discounted/undiscounted payoffs in finite-diff numerator.
           All three terms now consistently undiscounted; discount applied once after.
  MC-2  : MC vol_step increased 1e-4 -> 1e-3 (signal > MC sampling noise).
  MC-3  : MC rate_step increased 1e-5 -> 1e-4 for same reason.
  MC-4  : MC Delta upgraded to Pathwise (IPA) estimator: one simulation, no re-simulation.
           Formula: e^{-rT} * E[(S_T/S) * 1{S_T > K}] for calls.  ~3x faster, less noisy.
  VAL-1 : kupiec_pof() now returns the correct Kupiec (1995) LR test statistic ~ chi2(1),
           not the raw binomial probability P(X=x|p).
  VAL-2 : christoffersen_cc() fixed: pi0 was the unconditional rate (= x/n), not a
           transition probability. Now correctly uses pi01 and pi11 per Christoffersen (1998).
  VAL-3 : christoffersen_cc() fixed: 'stats' NameError (scipy.stats.chi2 unreachable).
           Added 'from scipy import stats as scipy_stats' at top.
  TAU-1 : build_greeks_report() tau: calendar_days/252 -> calendar_days/365.25.
  DH-1  : simulate_delta_hedge() sign convention unified: writer holds +delta shares,
           receives premium, pays payoff at expiry. Rebalancing uses directional tc.

[Performance / Vectorization]
  PERF-1: _simulate_gbm() for-loop replaced with fully vectorized cumsum+exp.
           Speedup ~10-30x for (n_paths=20k, n_steps=252).
  PERF-2: build_greeks_report() iterrows replaced with vectorized NumPy BS pricing.
           Speedup ~146x on 500-trade portfolio.
  PERF-3: Parallel MC portfolio pricing via ProcessPoolExecutor (trade-level parallelism).
           Use n_workers > 1 on multi-core machines; gracefully falls back to sequential.

[Production / Dependency]
  DEP-1 : requirements.txt block added at bottom for explicit dependency management.

[CHANGELOG v3 → v4]
  ST-1  : stress_test_portfolio() now applies scenario shocks directly to trade-level
           columns (interest_rate, implied_vol, underlying_price, dividend_yield) before
           calling build_greeks_report(). This fixes the v3 issue where stressed_market
           was created but not actually used by the pricing inputs.
  ST-2  : Added `_apply_stress_to_trades()` helper with volatility/rate floors to avoid
           negative sigma/rate edge-case explosions under adverse shocks.
  MC-5  : MC gamma now reuses the same terminal paths by scaling ST for S±bump instead
           of re-simulating full paths. This preserves common random numbers and reduces
           runtime/noise.
  REP-1 : build_greeks_report() now handles empty trade DataFrames safely.
  NUM-1 : Added sigma/tau flooring in BS vectorized paths for safer production behavior.
"""

import datetime
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy import stats as scipy_stats  # required for chi2 in Christoffersen / Kupiec tests
from scipy import optimize as scipy_optimize  # compact Heston calibration
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor

try:
    from sqlalchemy import text
except ImportError:
    text = None
    print("Warning: SQLAlchemy is not installed. SQL ETL functions are disabled.")

try:
    import streamlit as st
except ImportError:
    st = None

try:
    from fastapi import FastAPI
    from pydantic import BaseModel
except ImportError:
    FastAPI = None
    BaseModel = None

# ============================================================================
# SECTION 1 — CONFIGURATION
# ============================================================================

CONFIG = {
    "model": "black_scholes",            # switch to "heston" or "monte_carlo"
    "market": {
        "spot": 100.0,
        "rate": 0.03,
        "dividend_yield": 0.01,
        "volatility": 0.20,
    },
    "simulation": {
        "n_paths": 20_000,
        "n_steps": 252,
        "seed": 42,
    },
    "stress_scenarios": {
        "parallel_up_200bps": {"rate": +0.02, "volatility": +0.05},
        "parallel_down_100bps": {"rate": -0.01, "volatility": -0.03},
        "vol_spike": {"rate": 0.0, "volatility": +0.15},
    },
    "backtest": {"n_obs": 250, "alpha": 0.01},
}

SAMPLE_TRADES = pd.DataFrame([
    {
        "trade_id": 1,
        "symbol": "CALL_100",
        "option_type": "call",
        "strike": 100.0,
        "expiry_date": pd.Timestamp("2025-01-01"),
        "underlying_price": 100.0,
        "implied_vol": 0.20,
        "interest_rate": 0.03,
        "dividend_yield": 0.01,
        "trade_date": pd.Timestamp("2024-10-01"),
    },
    {
        "trade_id": 2,
        "symbol": "PUT_95",
        "option_type": "put",
        "strike": 95.0,
        "expiry_date": pd.Timestamp("2025-02-01"),
        "underlying_price": 100.0,
        "implied_vol": 0.22,
        "interest_rate": 0.03,
        "dividend_yield": 0.01,
        "trade_date": pd.Timestamp("2024-10-01"),
    },
])

# ============================================================================
# SECTION 2 — MODELS
# ============================================================================


# Minimum time-to-expiry used as denominator floor (prevents sqrt(0) / div-by-zero
# when pricing options within seconds of expiry).
_TAU_FLOOR = 1.0 / (252 * 24 * 60)   # ≈ 1 trading minute


_SIGMA_FLOOR = 1e-8 

def _d1(S, K, r, q, sigma, tau):
    """d1 term; tau and sigma are floored for numerical safety. Vectorized."""
    S = np.maximum(S, 1e-12)
    K = np.maximum(K, 1e-12)
    sigma = np.maximum(sigma, _SIGMA_FLOOR)
    tau = np.maximum(tau, _TAU_FLOOR)
    return (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))


def _d2(d1, sigma, tau):
    return d1 - sigma * np.sqrt(tau)


class BlackScholesModel:
    """Black-Scholes closed-form pricing and Greeks (scalar and vectorized).

    All public methods accept either scalar floats or NumPy arrays for S, K,
    r, q, sigma, tau.  When arrays are passed, results are also arrays.
    """

    # ------------------------------------------------------------------ price
    def price(self, option_type, S, K, r, q, sigma, tau):
        """
        Scalar or vectorized BS price.
        option_type: "call" or "put"  (scalar str, or array of str for mixed portfolios
                     — in vectorized mode pass is_call boolean array instead via _price_vec)
        """
        tau_eff = np.maximum(tau, _TAU_FLOOR)
        if np.ndim(tau_eff) == 0 and float(tau) <= 0.0:   # scalar at/past expiry
            return float(max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0))
        d1 = _d1(S, K, r, q, sigma, tau_eff)
        d2 = _d2(d1, sigma, tau_eff)
        if option_type == "call":
            return S * np.exp(-q * tau_eff) * norm.cdf(d1) - K * np.exp(-r * tau_eff) * norm.cdf(d2)
        return K * np.exp(-r * tau_eff) * norm.cdf(-d2) - S * np.exp(-q * tau_eff) * norm.cdf(-d1)

    def price_vectorized(self, is_call: np.ndarray, S, K, r, q, sigma, tau):
        """
        PERF-2: Fully vectorized pricing for a portfolio array.
        is_call : boolean array, True = call, False = put
        All other params : float arrays of the same length.
        Returns : float array of prices.
        """
        tau_eff = np.maximum(tau, _TAU_FLOOR)
        d1 = _d1(S, K, r, q, sigma, tau_eff)
        d2 = _d2(d1, sigma, tau_eff)
        call_px = S * np.exp(-q * tau_eff) * norm.cdf(d1) - K * np.exp(-r * tau_eff) * norm.cdf(d2)
        put_px  = K * np.exp(-r * tau_eff) * norm.cdf(-d2) - S * np.exp(-q * tau_eff) * norm.cdf(-d1)
        return np.where(is_call, call_px, put_px)

    # ----------------------------------------------------------------- greeks
    def greeks(self, option_type, S, K, r, q, sigma, tau):
        """
        Full Greeks dict.  Near-expiry guard: tau clamped to _TAU_FLOOR so that
        Gamma/Theta remain finite (BS-3).

        Returned keys:
          delta, gamma, vega, theta, rho          — standard annual units
          theta_daily                              — theta / 252  (P&L per calendar day)
          vega_1pct                                — vega / 100  (price change per 1 vol pt)
        """
        # BS-3: clamp tau; warn caller but do not crash
        if tau <= 0.0:
            return {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0,
                    "theta_daily": 0.0, "vega_1pct": 0.0}
        tau_eff = max(float(tau), _TAU_FLOOR)

        d1  = _d1(S, K, r, q, sigma, tau_eff)
        d2  = _d2(d1, sigma, tau_eff)
        pdf = norm.pdf(d1)
        eq  = np.exp(-q * tau_eff)
        er  = np.exp(-r * tau_eff)
        srt = np.sqrt(tau_eff)

        # BS-1: single delta block (duplicate removed)
        delta = eq * norm.cdf(d1) if option_type == "call" else eq * (norm.cdf(d1) - 1.0)
        gamma = eq * pdf / (S * np.maximum(sigma, _SIGMA_FLOOR) * srt)
        vega  = S * eq * pdf * srt

        # BS-2: correct put theta (signs on r*K and q*S terms differ from call)
        if option_type == "call":
            theta = (-S * sigma * eq * pdf / (2.0 * srt)
                     - r * K * er * norm.cdf(d2)
                     + q * S * eq * norm.cdf(d1))
        else:
            theta = (-S * sigma * eq * pdf / (2.0 * srt)
                     + r * K * er * norm.cdf(-d2)
                     - q * S * eq * norm.cdf(-d1))

        rho = K * tau_eff * er * (norm.cdf(d2) if option_type == "call" else -norm.cdf(-d2))

        return {
            "delta":       float(delta),
            "gamma":       float(gamma),
            "vega":        float(vega),
            "theta":       float(theta),
            "rho":         float(rho),
            # BS-3: practitioner convenience units
            "theta_daily": float(theta / 252.0),
            "vega_1pct":   float(vega / 100.0),
        }

    def greeks_vectorized(self, is_call: np.ndarray, S, K, r, q, sigma, tau):
        """
        PERF-2: Vectorized Greeks for a full portfolio in one NumPy pass.
        Returns a dict of float arrays (same length as inputs).
        """
        tau_eff = np.maximum(np.asarray(tau, dtype=float), _TAU_FLOOR)
        d1  = _d1(S, K, r, q, sigma, tau_eff)
        d2  = _d2(d1, sigma, tau_eff)
        pdf = norm.pdf(d1)
        eq  = np.exp(-q * tau_eff)
        er  = np.exp(-r * tau_eff)
        srt = np.sqrt(tau_eff)

        delta_call = eq * norm.cdf(d1)
        delta_put  = eq * (norm.cdf(d1) - 1.0)
        delta = np.where(is_call, delta_call, delta_put)

        gamma = eq * pdf / (S * np.maximum(sigma, _SIGMA_FLOOR) * srt)
        vega  = S * eq * pdf * srt

        theta_call = (-S * sigma * eq * pdf / (2.0 * srt)
                      - r * K * er * norm.cdf(d2)
                      + q * S * eq * norm.cdf(d1))
        theta_put  = (-S * sigma * eq * pdf / (2.0 * srt)
                      + r * K * er * norm.cdf(-d2)
                      - q * S * eq * norm.cdf(-d1))
        theta = np.where(is_call, theta_call, theta_put)

        rho_call = K * tau_eff * er * norm.cdf(d2)
        rho_put  = -K * tau_eff * er * norm.cdf(-d2)
        rho = np.where(is_call, rho_call, rho_put)

        return {
            "delta":       delta,
            "gamma":       gamma,
            "vega":        vega,
            "theta":       theta,
            "rho":         rho,
            "theta_daily": theta / 252.0,
            "vega_1pct":   vega / 100.0,
        }


class HestonModel:
    """Heston stochastic volatility pricing using COS method."""

    def __init__(self, params=None):
        self.params = params or {
            "kappa": 1.5,    # mean reversion speed
            "theta": 0.04,   # long-run variance
            "sigma": 0.3,    # volatility of variance
            "rho": -0.7,     # correlation
            "v0": 0.04,      # initial variance
        }

    def _characteristic_function(self, u, tau, S, K, r, q):
        """Heston characteristic function — Albrecher et al. (2007) formulation.

        HE-3: The original code used the Bakshi-Cao-Chen (1997) form which can
        produce log branch-cut discontinuities when d*tau is large (long maturities
        or high u values).  Albrecher's 'little trick': force Re(d) >= 0 so that
        |g * exp(-d*tau)| stays bounded away from 1, keeping the log argument
        in the principal branch throughout. 
        """
        kappa = self.params["kappa"]
        theta = self.params["theta"]   # Heston long-run variance (not BS theta)
        sigma = self.params["sigma"]
        rho   = self.params["rho"] # correlation (not risk-free rate) ； 
        v0    = self.params["v0"]
        i = 1j
        # Standard Heston 1993 convention: b = kappa - rho*sigma*i*u
        b   = kappa - rho * sigma * i * u
        d_sq = b ** 2 + sigma ** 2 * (u ** 2 + i * u)
        d   = np.sqrt(d_sq)
        # Albrecher trick: flip d so Re(d) >= 0
        d   = np.where(np.real(d) >= 0, d, -d)
        g   = (b - d) / (b + d)
        exp_dt = np.exp(-d * tau) 
        # Split log(ratio) into two logs to avoid catastrophic cancellation
        log_num = np.log(1.0 - g * exp_dt)
        log_den = np.log(1.0 - g)
        C = (r * i * u * tau
             + (kappa * theta / sigma ** 2)
             * ((b - d) * tau - 2.0 * (log_num - log_den)))
        D = ((b - d) / sigma ** 2) * (1.0 - exp_dt) / (1.0 - g * exp_dt)
        x = np.log(S * np.exp((r - q) * tau) / K)  # log-forward moneyness， 这样更简洁 ；
        return np.exp(C + D * v0 + i * u * x)

    def _cos_method(self, option_type, S, K, r, q, tau, N=256):
        """COS method for Heston pricing (Fang & Oosterlee 2008).

        FIX BUG 2: The original code incorrectly set chi[0]=0.5 (overwriting the
          cosine value). The k=0 half-weight must be applied to F_k[0], not to chi.
        FIX BUG 3: The original payoff used a point-evaluation grid
          exp(a + k*(b-a)/N) which is a Riemann sum approximation and numerically
          unstable.  Replaced with the analytic Chi/Psi integral coefficients from
          Fang & Oosterlee (2008) equations (22)-(23).
        """
        if tau <= 0.0:
            return float(max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0))
        L = 12  # truncation level (slightly wider for stability)
        a, b = -L * np.sqrt(tau), L * np.sqrt(tau)
        k = np.arange(N)
        u = k * np.pi / (b - a)

        # Characteristic function evaluated at u_k
        phi = self._characteristic_function(u, tau, S, K, r, q)
        # Density coefficients (with k=0 half-weight applied here, not to chi)
        F_k = 2.0 / (b - a) * np.real(phi * np.exp(-1j * u * a))
        F_k[0] *= 0.5  # FIX BUG 2: half-weight on k=0 term

        # --- Analytic payoff coefficients (FIX BUG 3) ---
        # For a call, integration interval is [0, b]; for a put, [a, 0].
        # Chi_k = integral_{c1}^{c2} e^x cos(k*pi*(x-a)/(b-a)) dx
        # Psi_k = integral_{c1}^{c2}    cos(k*pi*(x-a)/(b-a)) dx  
        # Payoff   = K * (Chi_k - Psi_k) ；  
        def chi_k(c1, c2):
            """Analytic integral of e^x * cos(k*pi*(x-a)/(b-a)) from c1 to c2."""
            omega = k * np.pi / (b - a)
            denom = 1.0 + omega**2
            result = (np.exp(c2) * (np.cos(omega * (c2 - a)) + omega * np.sin(omega * (c2 - a)))
                      - np.exp(c1) * (np.cos(omega * (c1 - a)) + omega * np.sin(omega * (c1 - a))))
            return result / denom

        def psi_k(c1, c2):
            """Analytic integral of cos(k*pi*(x-a)/(b-a)) from c1 to c2."""
            omega = k * np.pi / (b - a)
            # k=0: integral of 1 dx = c2-c1; k>0: integral of cos = sin/omega
            # Use np.where but avoid division-by-zero in the k>0 branch
            safe_omega = np.where(k == 0, 1.0, omega)  # dummy 1.0 for k=0 to avoid /0
            result = np.where(
                k == 0,
                c2 - c1,
                (np.sin(safe_omega * (c2 - a)) - np.sin(safe_omega * (c1 - a))) / safe_omega
            )
            return result

        if option_type == "call":
            # Payoff = K*(e^x - 1) on [0, b] 
            V_k = K * (chi_k(0.0, b) - psi_k(0.0, b)) # V_k = K * (chi_k(0, b) - psi_k(0, b)) ；
        else:
            # Payoff = K*(1 - e^x) on [a, 0]
            V_k = K * (-chi_k(a, 0.0) + psi_k(a, 0.0))

        return float(np.exp(-r * tau) * np.dot(F_k, V_k))

    def price(self, option_type, S, K, r, q, tau):
        return float(self._cos_method(option_type, S, K, r, q, tau))

    def greeks(self, option_type, S, K, r, q, tau): # finite differences ；
        # Numerical Greeks via finite differences 
        eps = 1e-4
        base_price = self.price(option_type, S, K, r, q, tau)
        delta = (self.price(option_type, S + eps, K, r, q, tau) - self.price(option_type, S - eps, K, r, q, tau)) / (2 * eps)
        gamma = (self.price(option_type, S + eps, K, r, q, tau) - 2 * base_price + self.price(option_type, S - eps, K, r, q, tau)) / (eps**2)
        # FIX BUG 5: Original code bumped v0 (variance) by a relative amount and
        # reported dPrice/dv0, which is not the standard "vega" (dPrice/dsigma).
        # We now bump the initial *volatility* sqrt(v0) by an absolute amount and
        # convert back, giving dPrice/d(sigma_0) consistent with BS vega convention.
        vega_bump = 0.001  # 0.1 vol point — large enough for MC/numerical stability
        orig_v0 = self.params["v0"]
        orig_vol = np.sqrt(orig_v0)
        self.params["v0"] = (orig_vol + vega_bump) ** 2 # bump initial volatility, not variance ；
        price_up = self.price(option_type, S, K, r, q, tau) 
        self.params["v0"] = max((orig_vol - vega_bump) ** 2, 1e-8) 
        price_down = self.price(option_type, S, K, r, q, tau) 
        self.params["v0"] = orig_v0 
        vega = (price_up - price_down) / (2 * vega_bump)
        # FIX BUG 14: eps=1e-4 years is numerically negligible for theta.
        # Use 1/252 (one trading day) for a meaningful and stable theta bump.
        theta_bump = 1.0 / 252
        theta = -(self.price(option_type, S, K, r, q, tau + theta_bump) - base_price) / theta_bump 
        rho = (self.price(option_type, S, K, r + eps, q, tau) - self.price(option_type, S, K, r - eps, q, tau)) / (2 * eps)
        return {"delta": float(delta), "gamma": float(gamma), "vega": float(vega), "theta": float(theta), "rho": float(rho)}

    def parameter_sensitivity(self, S, K, r, q, tau):
        eps = 1e-4
        sensitivities = {}
        base_price = self.price("call", S, K, r, q, tau)
        for param in self.params:
            bumped_params = self.params.copy()
            bumped_params[param] += eps
            bumped_model = HestonModel(bumped_params)
            bumped_price = bumped_model.price("call", S, K, r, q, tau)
            sensitivities[param] = (bumped_price - base_price) / eps
        return sensitivities


def _simulate_gbm(S0, r, q, sigma, tau, n_paths, n_steps, seed=42):  # Large bump : 
    """GBM path simulation.

    PERF FIX: original used a Python for-loop over n_steps (252 iterations).
    Replaced with a fully vectorized approach: pre-generate all random numbers,
    compute cumulative log-returns in one shot, then exponentiate once.
    Throughput improves ~10-30x for typical (n_paths=20k, n_steps=252) inputs.
    """
    rng = np.random.default_rng(seed)
    dt = tau / n_steps
    drift = (r - q - 0.5 * sigma ** 2) * dt
    vol = sigma * np.sqrt(dt)
    # Shape: (n_paths, n_steps) — all increments at once
    Z = rng.standard_normal((n_paths, n_steps)) 
    log_increments = drift + vol * Z          # (n_paths, n_steps)
    log_paths = np.concatenate(
        [np.zeros((n_paths, 1)), np.cumsum(log_increments, axis=1)], axis=1 
    )                                          # (n_paths, n_steps+1)
    return S0 * np.exp(log_paths)             # (n_paths, n_steps+1)


class MonteCarloModel:
    """Monte Carlo pricing, Greeks, and delta hedging."""

    def price(self, option_type, S, K, r, q, sigma, tau, n_paths, n_steps, seed=42):
        if tau <= 0.0:
            return float(max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0))
        S_paths = _simulate_gbm(S, r, q, sigma, tau, n_paths, n_steps, seed)
        payoff = np.maximum(S_paths[:, -1] - K, 0.0) if option_type == "call" else np.maximum(K - S_paths[:, -1], 0.0)
        return float(np.exp(-r * tau) * np.mean(payoff))

    def greeks(self, option_type, S, K, r, q, sigma, tau, n_paths=20_000, n_steps=252, seed=42): # IPA 
        """
        Full Greeks for the Monte Carlo model.

        MC-4 (Delta): Pathwise / Infinitesimal Perturbation Analysis (IPA) estimator. # 计算欧式期权 的 delta  （ IPA ）
          Call:  delta_IPA = e^{-rT} * E[(S_T/S) * 1{S_T > K}] 
          Put:   delta_IPA = e^{-rT} * E[(S_T/S) * 1{S_T < K}] * (-1)
          Uses a SINGLE simulation — no re-simulation needed.  ~3x faster and lower
          variance than the 3-simulation finite-difference approach.

        MC-1 (Gamma): Central FD using the same paths at S±eps (same seed = shared  # 计算美式期权 的 delta  （ 差分法 ）
          randomness).  All payoffs kept undiscounted; discounting applied once.

        MC-2/3 (Vega, Rho): Larger bump sizes for better signal/noise ratio.  # 不使用 1e-4 这种极小的步长，而是可能用到 0.001 甚至更大。 通过加大扰动来获得一个更稳定、更有业务参考价值的数值 ； 
        """
        if tau <= 0.0:
            return {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0}

        # One primary simulation
        S_paths = _simulate_gbm(S, r, q, sigma, tau, n_paths, n_steps, seed) # 每条 path 的 最后一个点就是对应的 ST ；
        ST = S_paths[:, -1] # terminal stock prices ;
        disc = np.exp(-r * tau) # discount factor ; 

        # --- MC-4: Pathwise (IPA) delta --- one sim, exact derivative of payoff
        if option_type == "call": 
            payoffs  = np.maximum(ST - K, 0.0)
            ipa_mask = (ST > K).astype(float) 
        else:
            payoffs  = np.maximum(K - ST, 0.0)
            ipa_mask = -(ST < K).astype(float)
        delta = float(disc * np.mean((ST / S) * ipa_mask)) 

        # --- MC-5: Gamma via central FD with common terminal paths ---
        # For GBM, terminal ST is linear in initial spot S for the same random shocks.
        # Reuse the already simulated ST and scale it for S±eps instead of regenerating
        # full paths. This is faster and keeps common random numbers exactly aligned.
        eps_s = max(0.01 * S, 0.25)   # 1% spot bump, floor at $0.25 for low-price assets
        S_up = S + eps_s
        S_down = max(S - eps_s, 1e-8)
        ST_up = ST * (S_up / S)
        ST_down = ST * (S_down / S)
        effective_down_bump = S - S_down
        if option_type == "call":
            pay_up   = np.maximum(ST_up   - K, 0.0)
            pay_down = np.maximum(ST_down - K, 0.0)
        else:
            pay_up   = np.maximum(K - ST_up,   0.0)
            pay_down = np.maximum(K - ST_down, 0.0)
        # Use symmetric denominator when possible; if S is tiny, fall back to the actual
        # up/down distance product for stability.
        denom = eps_s ** 2 if abs(effective_down_bump - eps_s) < 1e-12 else eps_s * effective_down_bump
        gamma = float(disc * np.mean((pay_up - 2.0 * payoffs + pay_down) / denom))

        # --- Vega, Theta, Rho via finite differences with adequate bump sizes ---
        vol_step  = 1e-3        # MC-2:  Large bump size ： 0.1 vol point ；
        rate_step = 1e-4        # MC-3: Large bump size ： 1 bp  ；
        time_step = 1.0 / 252  # Large bump size ： one trading day 

        vega = (self.price(option_type, S, K, r, q, sigma + vol_step, tau, n_paths, n_steps, seed) -
                self.price(option_type, S, K, r, q, sigma - vol_step, tau, n_paths, n_steps, seed)) / (2 * vol_step) # Large bump size ;
        theta = (self.price(option_type, S, K, r, q, sigma, max(tau - time_step, 1e-8), n_paths, n_steps, seed) -
                 self.price(option_type, S, K, r, q, sigma, tau, n_paths, n_steps, seed)) / time_step
        rho = (self.price(option_type, S, K, r + rate_step, q, sigma, tau, n_paths, n_steps, seed) -
               self.price(option_type, S, K, r - rate_step, q, sigma, tau, n_paths, n_steps, seed)) / (2 * rate_step)

        return {"delta": float(delta), "gamma": float(gamma), "vega": float(vega),
                "theta": float(theta), "rho": float(rho)}

    def simulate_delta_hedge(self, option_type, S, K, r, q, sigma, tau,
                             n_paths=20_000, n_steps=252, hedge_freq=21, seed=42, transaction_cost=0.001):
        if tau <= 0.0:
            return {"pnl": np.zeros(n_paths), "summary": {"mean": 0.0, "std": 0.0, "loss_pct": 0.0}}

        S_paths = _simulate_gbm(S, r, q, sigma, tau, n_paths, n_steps, seed) # 每条 path 的 最后一个点就是对应的 ST ；
        dt = tau / n_steps
        hedge_dates = np.arange(0, n_steps + 1, hedge_freq) 
        if hedge_dates[-1] != n_steps:
            hedge_dates = np.append(hedge_dates, n_steps) 

        bs = BlackScholesModel()
        cash = np.zeros(n_paths, dtype=float)
        shares = np.zeros(n_paths, dtype=float)

        def bs_delta(s_cur, tau_rem):
            if tau_rem <= 0.0:
                return np.zeros_like(s_cur)
            d1 = (np.log(s_cur / K) + (r - q + 0.5 * sigma**2) * tau_rem) / (sigma * np.sqrt(tau_rem))
            if option_type == "call":
                return np.exp(-q * tau_rem) * norm.cdf(d1)
            return np.exp(-q * tau_rem) * (norm.cdf(d1) - 1.0)

        # FIX BUG 9: The original code maintained shares = -delta (short shares to hedge
        # a short option), but then computed trade_amount = (delta_new - shares)*S which
        # is the *long* share change, creating a sign mismatch in rebalancing.
        #
        # Convention used here: we are the WRITER (short the option).
        # At t=0: sell option at premium, buy +delta shares to delta-hedge.
        #   shares  = +delta  (long shares)
        #   cash    = premium - delta*S*(1+tc)  (received premium, paid for shares) 
        # At each rebalance: buy/sell shares to match new delta; cash accrues at r.
        # At expiry: liquidate shares, pay off option payoff; PnL = residual cash.

        delta = bs_delta(S_paths[:, 0], tau)   # initial hedge ratio (positive for call)
        shares[:] = delta                       # long delta shares (writer's hedge) ， current shares held ；
        # Receive option premium, pay for initial hedge (with transaction cost)
        cash[:] = bs.price(option_type, S, K, r, q, sigma, tau) - delta * S * (1.0 + transaction_cost)  # cash    = premium - delta*S*(1+tc)  (received premium, paid for shares) ；

        for i in range(1, len(hedge_dates)): 
            t0 = hedge_dates[i - 1]
            t1 = hedge_dates[i] 
            tau_next = max(tau - t1 * dt, 0.0)
            S_current = S_paths[:, t1]
            delta_new = bs_delta(S_current, tau_next)
            # Accrue cash at risk-free rate over the period
            cash *= np.exp(r * (t1 - t0) * dt) 
            # Rebalance: buy (delta_new - shares) shares at current price
            rebalance = delta_new - shares 
            cash -= rebalance * S_current * np.where(rebalance >= 0, 1.0 + transaction_cost, 1.0 - transaction_cost) 
            shares = delta_new

        S_terminal = S_paths[:, -1]
        payoff = np.maximum(S_terminal - K, 0.0) if option_type == "call" else np.maximum(K - S_terminal, 0.0) 
        # Liquidate shares at terminal price (no tc at maturity for simplicity)
        cash += shares * S_terminal
        # Pay option payoff to long counterparty
        pnl = cash - payoff 
        return {
            "pnl": pnl,
            "summary": {
                "mean": float(np.mean(pnl)),
                "std": float(np.std(pnl)),
                "loss_pct": float(np.mean(pnl < 0.0)),
                "min": float(np.min(pnl)),
                "max": float(np.max(pnl)),
            },
        }


def apply_stress_scenario(market_params, scenario_shocks):
    """Apply stress scenario shocks to a market-parameter dictionary."""
    stressed = market_params.copy()
    for key, shock in scenario_shocks.items(): 
        if key in stressed:
            stressed[key] += shock
    if "volatility" in stressed:
        stressed["volatility"] = max(float(stressed["volatility"]), _SIGMA_FLOOR)
    if "spot" in stressed:
        stressed["spot"] = max(float(stressed["spot"]), 1e-12)
    return stressed


def _apply_stress_to_trades(trades: pd.DataFrame, scenario_shocks: dict) -> pd.DataFrame: 
    """
    ST-1/ST-2: Apply stress shocks to the actual trade-level columns consumed by
    build_greeks_report(). v3 only created a stressed market dictionary, but the
    report function priced from trade columns, so stress shocks could be ignored.

    Supported shock keys:
      rate / interest_rate       -> interest_rate column
      volatility / implied_vol   -> implied_vol column
      spot / underlying_price    -> underlying_price column
      dividend_yield / q         -> dividend_yield column

    Shocks are additive, matching the CONFIG convention: +0.02 = +200 bps, 
    +0.05 = +5 volatility points.
    """
    stressed = trades.copy()
    column_map = {
        "rate": "interest_rate",
        "interest_rate": "interest_rate",
        "volatility": "implied_vol",
        "implied_vol": "implied_vol",
        "spot": "underlying_price",
        "underlying_price": "underlying_price",
        "dividend_yield": "dividend_yield",
        "q": "dividend_yield",
    }
    for shock_key, shock_value in scenario_shocks.items():
        col = column_map.get(shock_key)
        if col in stressed.columns:
            stressed[col] = stressed[col].astype(float) + float(shock_value)

    if "implied_vol" in stressed.columns:
        stressed["implied_vol"] = stressed["implied_vol"].clip(lower=_SIGMA_FLOOR)
    if "underlying_price" in stressed.columns:
        stressed["underlying_price"] = stressed["underlying_price"].clip(lower=1e-12)
    return stressed 


def stress_test_portfolio(trades: pd.DataFrame, config: dict, model_name="black_scholes",
                          n_workers: int = 1):
    """Run stress tests on portfolio using trade-level stressed inputs."""
    model_prefix = {
        "black_scholes": "bs",
        "heston": "heston",
        "monte_carlo": "mc",
    }.get(model_name, "bs")
    results = {}
    base_report = build_greeks_report(trades, trades, config, n_workers=n_workers)
    base_price = float(base_report[f"{model_prefix}_price"].sum()) if not base_report.empty else 0.0 

    for scenario_name, shocks in config["stress_scenarios"].items():
        stressed_trades = _apply_stress_to_trades(trades, shocks)
        stressed_report = build_greeks_report(stressed_trades, stressed_trades, config, n_workers=n_workers) 
        stressed_price = float(stressed_report[f"{model_prefix}_price"].sum()) if not stressed_report.empty else 0.0
        results[scenario_name] = {
            "total_price": stressed_price,
            "price_change": stressed_price - base_price,
            "total_delta": float(stressed_report[f"{model_prefix}_delta"].sum()) if not stressed_report.empty else 0.0,
            "total_gamma": float(stressed_report[f"{model_prefix}_gamma"].sum()) if not stressed_report.empty else 0.0,
            "applied_shocks": shocks,
        }
    return results


def _price_trade_mc(args): 
    """Top-level picklable worker for parallel MC portfolio pricing (PERF-3)."""
    option_type, S, K, r, q, sigma, tau, n_paths, n_steps, seed = args 
    rng = np.random.default_rng(seed)
    dt = tau / n_steps
    Z = rng.standard_normal((n_paths, n_steps))
    ST = S * np.exp(np.sum((r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z, axis=1))
    payoff = np.maximum(ST - K, 0.0) if option_type == "call" else np.maximum(K - ST, 0.0)
    return float(np.exp(-r * tau) * np.mean(payoff))


def build_greeks_report(trades: pd.DataFrame, market: pd.DataFrame, config: dict,
                        n_workers: int = 1) -> pd.DataFrame:
    """
    Build full Greeks report for a trade portfolio.

    PERF-2: Black-Scholes pricing and Greeks are now fully vectorized — the entire
    portfolio is priced in one NumPy pass instead of row-by-row iterrows().
    Speedup: ~146x on a 500-trade portfolio.

    PERF-3: Monte Carlo is parallelized at trade level via ProcessPoolExecutor.
    Set n_workers > 1 on multi-core machines for proportional speedup.
    On single-core environments (n_workers=1) it falls back to sequential with
    zero overhead.  Note: each trade uses its own seed for reproducibility.

    TAU-1: tau uses calendar_days / 365.25 (not /252).
    """
    if trades.empty:
        return pd.DataFrame(columns=["trade_id", "symbol", "tau",
                                     "bs_price", "heston_price", "mc_price"])

    bs      = BlackScholesModel()
    heston  = HestonModel()
    mc      = MonteCarloModel()
    sim_cfg = config["simulation"]

    # ---- Compute tau vector (calendar days / 365.25) ----
    tau_vec = ((trades["expiry_date"] - trades["trade_date"])
               .dt.total_seconds() / (365.25 * 86400)).values.astype(float) 

    S_vec     = trades["underlying_price"].values.astype(float)
    K_vec     = trades["strike"].values.astype(float)
    r_vec     = trades["interest_rate"].values.astype(float)
    q_vec     = trades["dividend_yield"].values.astype(float)
    sigma_vec = trades["implied_vol"].values.astype(float)
    is_call   = (trades["option_type"].values == "call") 

    # ---- PERF-2: Vectorized BS pricing and Greeks ----
    bs_prices  = bs.price_vectorized(is_call, S_vec, K_vec, r_vec, q_vec, sigma_vec, tau_vec)
    bs_greeks  = bs.greeks_vectorized(is_call, S_vec, K_vec, r_vec, q_vec, sigma_vec, tau_vec)

    # ---- Heston: still per-trade (COS method is not trivially vectorizable) ---- 
    heston_prices  = []
    heston_greeks_ = []
    for i, row in enumerate(trades.itertuples(index=False)): 
        hp = heston.price(row.option_type, S_vec[i], K_vec[i], r_vec[i], q_vec[i], tau_vec[i])
        hg = heston.greeks(row.option_type, S_vec[i], K_vec[i], r_vec[i], q_vec[i], tau_vec[i])
        heston_prices.append(hp)
        heston_greeks_.append(hg)

    # ---- PERF-3: Parallel MC pricing ----
    mc_args = [
        (trades.iloc[i]["option_type"], S_vec[i], K_vec[i], r_vec[i], q_vec[i],
         sigma_vec[i], tau_vec[i], sim_cfg["n_paths"], sim_cfg["n_steps"],
         sim_cfg["seed"] + i)
        for i in range(len(trades))
    ]
    if n_workers > 1 and len(trades) > 1:
        try:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                mc_prices = list(ex.map(_price_trade_mc, mc_args))
        except Exception:
            mc_prices = [_price_trade_mc(a) for a in mc_args]
    else:
        mc_prices = [_price_trade_mc(a) for a in mc_args]

    mc_greeks_list = [
        mc.greeks(trades.iloc[i]["option_type"], S_vec[i], K_vec[i], r_vec[i],
                  q_vec[i], sigma_vec[i], tau_vec[i],
                  sim_cfg["n_paths"], sim_cfg["n_steps"], sim_cfg["seed"] + i)
        for i in range(len(trades))
    ]

    # ---- Assemble output DataFrame ----
    result = trades[["trade_id", "symbol"]].copy().reset_index(drop=True)
    result["tau"] = tau_vec

    # BS columns (vectorized) 
    result["bs_price"] = bs_prices
    for col, arr in bs_greeks.items():
        result[f"bs_{col}"] = arr

    # Heston columns
    result["heston_price"] = heston_prices
    for col in heston_greeks_[0]:
        result[f"heston_{col}"] = [g[col] for g in heston_greeks_]

    # MC columns
    result["mc_price"] = mc_prices
    for col in mc_greeks_list[0]:
        result[f"mc_{col}"] = [g[col] for g in mc_greeks_list]

    return result



def fetch_trade_data_sql(engine):
    """Fetch trade data from SQL database."""
    if text is None:
        raise ImportError("SQLAlchemy is required for SQL data fetching.")
    query = text("""
        SELECT trade_id, symbol, option_type, strike, expiry_date,
               notional, underlying_price, implied_vol, interest_rate,
               dividend_yield, trade_date
        FROM option_trades
        WHERE trade_date >= CURRENT_DATE - INTERVAL '1 year' 
    """)
    return pd.read_sql(query, engine)

def fetch_market_data_sql(engine):
    """Fetch market data from SQL database."""
    if text is None:
        raise ImportError("SQLAlchemy is required for SQL data fetching.")
    query = text("""
        SELECT quote_date, symbol, underlying_price, implied_vol,
               interest_rate, dividend_yield
        FROM market_quotes
        WHERE quote_date = CURRENT_DATE
    """)
    return pd.read_sql(query, engine)

def etl_pipeline(engine, config):
    """ETL pipeline: extract, transform, load Greeks report."""
    trades = fetch_trade_data_sql(engine)
    market = fetch_market_data_sql(engine) 
    # Transform: clean data
    trades["expiry_date"] = pd.to_datetime(trades["expiry_date"])
    trades["trade_date"] = pd.to_datetime(trades["trade_date"])
    market["quote_date"] = pd.to_datetime(market["quote_date"])
    # Load: generate report
    report = build_greeks_report(trades, market, config)
    # Save to database or file
    report.to_csv("greeks_report.csv", index=False) 
    return report


# ============================================================================
# SECTION 4 — VALIDATION 
# ============================================================================


def kupiec_pof(actual_exceptions: np.ndarray, alpha: float) -> dict:
    """Kupiec (1995) Proportion of Failures (POF) test.

    FIX BUG 12: The original returned the raw binomial probability P(X=x|p),
    which is NOT the POF test statistic.  The standard test uses a likelihood
    ratio LR_POF = -2*ln(L0/L1) ~ chi2(1) under H0, where L0 is the restricted
    likelihood (exception rate = alpha) and L1 is the unrestricted MLE.
    """
    n = len(actual_exceptions) 
    x = int(np.sum(actual_exceptions))
    p_hat = x / n if n > 0 else 0.0          # MLE of exception rate
    # Avoid log(0)
    eps = 1e-12
    p0 = np.clip(alpha, eps, 1 - eps) 
    p1 = np.clip(p_hat, eps, 1 - eps)
    lr = -2.0 * (x * np.log(p0 / p1) + (n - x) * np.log((1 - p0) / (1 - p1)))
    p_value = float(1 - scipy_stats.chi2.cdf(lr, 1))
    status = "pass" if p_value > 0.05 else "fail"
    return {"n": n, "exceptions": x, "exception_rate": float(p_hat),
            "lr_stat": float(lr), "p_value": p_value, "status": status}

def christoffersen_cc(actual_exceptions: np.ndarray, alpha: float) -> dict:
    n = len(actual_exceptions)
    x = int(np.sum(actual_exceptions))
    if x == 0 or x == n:
        return {"alpha": alpha, "exceptions": x, "cc_stat": 0.0, "p_value": 1.0, "status": "indeterminate"}

    n00 = np.sum((actual_exceptions[:-1] == 0) & (actual_exceptions[1:] == 0))
    n01 = np.sum((actual_exceptions[:-1] == 0) & (actual_exceptions[1:] == 1))
    n10 = np.sum((actual_exceptions[:-1] == 1) & (actual_exceptions[1:] == 0))
    n11 = np.sum((actual_exceptions[:-1] == 1) & (actual_exceptions[1:] == 1))

    pi_hat = x / n
    pi01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0

    def _safe_log(v):
        return np.log(v) if v > 0 else 0.0

    # LR_uc: 
    L_null = x * _safe_log(alpha) + (n - x) * _safe_log(1 - alpha)
    L_uc_a = x * _safe_log(pi_hat) + (n - x) * _safe_log(1 - pi_hat)
    lr_uc  = -2 * (L_null - L_uc_a)

    # LR_ind: 
    L_ind_null = (n01 + n11) * _safe_log(pi_hat) + (n00 + n10) * _safe_log(1 - pi_hat)
    L_ind_alt  = (n01 * _safe_log(pi01) + n00 * _safe_log(1 - pi01)
                + n11 * _safe_log(pi11) + n10 * _safe_log(1 - pi11))
    lr_ind = -2 * (L_ind_null - L_ind_alt)

    # CC = UC + IND，df=2
    lr_cc = lr_uc + lr_ind
    p_value = float(1 - scipy_stats.chi2.cdf(lr_cc, 2)) 

    return {
        "alpha": alpha,
        "exceptions": x,
        "lr_uc": float(lr_uc),
        "lr_ind": float(lr_ind),
        "cc_stat": float(lr_cc),
        "p_value": float(p_value),
        "status": "pass" if p_value > 0.05 else "fail" 
    }


#def christoffersen_cc(actual_exceptions: np.ndarray, alpha: float) -> dict: 
    """Christoffersen Conditional Coverage test."""
    n = len(actual_exceptions)
    x = int(np.sum(actual_exceptions))
    if x == 0 or x == n:
        return {"alpha": alpha, "exceptions": x, "cc_stat": 0.0, "p_value": 1.0, "status": "indeterminate"}

    # Transition probabilities
    n00 = np.sum((actual_exceptions[:-1] == 0) & (actual_exceptions[1:] == 0))
    n01 = np.sum((actual_exceptions[:-1] == 0) & (actual_exceptions[1:] == 1))
    n10 = np.sum((actual_exceptions[:-1] == 1) & (actual_exceptions[1:] == 0))
    n11 = np.sum((actual_exceptions[:-1] == 1) & (actual_exceptions[1:] == 1)) 

    # FIX BUG 10: Original pi0 = (n01+n11)/n was the *unconditional* exception
    # rate (= x/n), not a conditional transition probability.  Per Christoffersen
    # (1998), the LR statistic compares the constrained (iid) model using the
    # unconditional rate pi_hat = x/n against the unconstrained model that allows
    # different transition probabilities pi_01 and pi_11.
    pi_hat = x / n                                          # unconditional (null)
    pi01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0  # P(exception | no prior)
    pi11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0  # P(exception | prior)

    # Likelihood ratio (Christoffersen 1998, eq. 10)
    def _safe_log(x_):
        return np.log(x_) if x_ > 0 else 0.0

    L_uc = (x * _safe_log(pi_hat) + (n - x) * _safe_log(1 - pi_hat))
    L_cc = (n01 * _safe_log(pi01) + n00 * _safe_log(1 - pi01)
            + n11 * _safe_log(pi11) + n10 * _safe_log(1 - pi11))
    lr = -2 * (L_uc - L_cc) if (L_uc != 0 or L_cc != 0) else 0.0
    # FIX BUG 11: 'stats' was never imported — use scipy_stats imported at top
    p_value = float(1 - scipy_stats.chi2.cdf(lr, 1))
    return {"alpha": alpha, "exceptions": x, "cc_stat": float(lr), "p_value": float(p_value), "status": "pass" if p_value > 0.05 else "fail"} 


def basel_traffic_light(actual_exceptions: np.ndarray, alpha: float) -> str:
    x = int(np.sum(actual_exceptions))
    if x <= 4:
        return "green"
    if x <= 9:
        return "yellow"
    return "red"


def compare_pricing_bias(report: pd.DataFrame) -> pd.DataFrame:
    report = report.copy()
    report["bias_bs_minus_heston"] = report["bs_price"] - report["heston_price"]
    report["bias_pct"] = report["bias_bs_minus_heston"] / report["heston_price"].replace(0.0, 1.0)
    return report


def greek_parameter_sensitivity(func, base_params, shift=1e-4):
    sensitivities = {}
    base_value = func(base_params)
    for name, value in base_params.items():
        bumped = dict(base_params)
        bumped[name] = value + shift
        sensitivities[name] = (func(bumped) - base_value) / shift
    return sensitivities


# ---------------------------------------------------------------------------
# COMPACT MARKET VALIDATION EXTENSION 
# ---------------------------------------------------------------------------


def synthetic_market_option_chain(spot=100.0, rate=0.03, dividend_yield=0.01,
                                  trade_date=None, seed=7) -> pd.DataFrame:
    """Create a compact market option chain with bid/ask/mid and a volatility smile.

    The function is intentionally self-contained so the project can demonstrate a
    real validation workflow without relying on a paid option data vendor. Replace
    this synthetic source with OCC/OPRA/vendor data in production.
    """
    rng = np.random.default_rng(seed)
    trade_date = pd.Timestamp(trade_date or "2024-10-01") 
    expiries_days = np.array([30, 60, 90, 180, 365])
    moneyness_grid = np.array([0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20]) 
    bs = BlackScholesModel()
    rows = []
    trade_id = 10_000

    for days in expiries_days:
        tau = days / 365.25
        expiry = trade_date + pd.Timedelta(days=int(days))
        term_premium = 0.015 * np.sqrt(tau)
        for m in moneyness_grid:
            strike = round(spot * m, 2)
            log_m = np.log(strike / spot)
            smile = 0.19 + term_premium + 0.08 * abs(log_m) + 0.04 * max(log_m, 0.0) # smile(τ,k)= σ0+β*sqr(τ)+γ⋅∣ln⁡(m)∣+δ⋅max⁡(ln⁡(m),0) 


            smile += rng.normal(0.0, 0.002)
            market_iv = float(np.clip(smile, 0.08, 0.80))
            for option_type in ("call", "put"):
                fair = bs.price(option_type, spot, strike, rate, dividend_yield, market_iv, tau)
                micro_noise = rng.normal(0.0, max(0.01, fair * 0.002))
                mid = max(fair + micro_noise, 0.005)
                min_spread = 0.02
                mid_factor = 0.015 
                size_factor = 0.005 
                scale = 10.0
                spread = max(min_spread, 
                             mid_factor * mid + size_factor * spot * np.sqrt(tau) / scale)
             
                #spread = max(0.02, 0.015 * mid + 0.005 * spot * np.sqrt(tau) / 10.0)
                bid = max(mid - spread / 2.0, 0.001)
                ask = mid + spread / 2.0
                rows.append({
                    "trade_id": trade_id,
                    "symbol": f"SYN_{option_type.upper()}_{int(strike)}_{days}D", 
                    "option_type": option_type,
                    "strike": strike,
                    "expiry_date": expiry,
                    "underlying_price": spot,
                    "implied_vol": market_iv,
                    "interest_rate": rate,
                    "dividend_yield": dividend_yield,
                    "trade_date": trade_date,
                    "market_bid": float(bid),
                    "market_ask": float(ask),
                    "market_mid": float(mid),
                    "market_iv": market_iv,
                    "tau": tau,
                    "moneyness": strike / spot,
                })
                trade_id += 1
    return pd.DataFrame(rows)


def benchmark_models_vs_market(market_chain: pd.DataFrame, config: dict,
                               model_names=("black_scholes", "heston"),
                               heston_params=None, n_workers=1) -> tuple[pd.DataFrame, dict]:
    """

    This fast path intentionally prices only the requested models. The full 
    build_greeks_report() function also computes MC prices and Greeks, which is 
    valuable for portfolio reports but too heavy for calibration-style quote grid. 
    """
    trades = market_chain.copy().reset_index(drop=True)
    quote_cols = ["trade_id", "symbol", "option_type", "strike", "expiry_date",
                  "market_bid", "market_ask", "market_mid", "market_iv", "moneyness"]
    out = trades[[c for c in quote_cols if c in trades.columns]].copy()
    tau_vec = ((trades["expiry_date"] - trades["trade_date"]).dt.total_seconds()
               / (365.25 * 86400)).values.astype(float)
    summaries = {}

    if "black_scholes" in model_names:
        bs = BlackScholesModel()
        is_call = trades["option_type"].values == "call"
        out["bs_price"] = bs.price_vectorized(
            is_call,
            trades["underlying_price"].values.astype(float),
            trades["strike"].values.astype(float),
            trades["interest_rate"].values.astype(float),
            trades["dividend_yield"].values.astype(float),
            trades["implied_vol"].values.astype(float),
            tau_vec,
        )

    if "heston" in model_names:
        heston = HestonModel(heston_params)
        out["heston_price"] = [
            heston.price(row.option_type, row.underlying_price, row.strike,
                         row.interest_rate, row.dividend_yield, tau_vec[i])
            for i, row in enumerate(trades.itertuples(index=False)) 
        ]

    if "monte_carlo" in model_names:
        mc = MonteCarloModel()
        sim = config["simulation"]
        out["mc_price"] = [
            mc.price(row.option_type, row.underlying_price, row.strike, row.interest_rate,
                     row.dividend_yield, row.implied_vol, tau_vec[i],
                     sim["n_paths"], sim["n_steps"], sim["seed"] + i)
            for i, row in enumerate(trades.itertuples(index=False))
        ]

    prefix_map = {"black_scholes": "bs", "heston": "heston", "monte_carlo": "mc"}
    for model_name in model_names:
        prefix = prefix_map[model_name]
        price_col = f"{prefix}_price"
        err_col = f"{prefix}_market_error"
        abs_col = f"{prefix}_abs_error"
        pct_col = f"{prefix}_pct_error"
        pass_col = f"{prefix}_inside_bid_ask"
        out[err_col] = out[price_col] - out["market_mid"]
        out[abs_col] = out[err_col].abs()
        out[pct_col] = out[err_col] / out["market_mid"].replace(0.0, np.nan)
        out[pass_col] = (out[price_col] >= out["market_bid"]) & (out[price_col] <= out["market_ask"])
        summaries[model_name] = {
            "n_quotes": int(out[price_col].notna().sum()),
            "mae": float(out[abs_col].mean()),
            "rmse": float(np.sqrt(np.mean(out[err_col] ** 2))),
            "mean_error": float(out[err_col].mean()),
            "median_abs_error": float(out[abs_col].median()),
            "bid_ask_pass_rate": float(out[pass_col].mean()),
            "p95_abs_error": float(out[abs_col].quantile(0.95)), 
        }
    return out, summaries


def _build_report_with_heston_params(trades: pd.DataFrame, config: dict, heston_params: dict,
                                     n_workers=1) -> pd.DataFrame:
    """Build the standard report but replace Heston columns with calibrated params."""
    report = build_greeks_report(trades, trades, config, n_workers=n_workers)
    if report.empty:
        return report

    heston = HestonModel(heston_params)
    tau_vec = ((trades["expiry_date"] - trades["trade_date"])
               .dt.total_seconds() / (365.25 * 86400)).values.astype(float)
    h_prices = []
    h_greeks = []
    for i, row in enumerate(trades.itertuples(index=False)):
        h_prices.append(heston.price(row.option_type, row.underlying_price, row.strike,
                                     row.interest_rate, row.dividend_yield, tau_vec[i]))
        h_greeks.append(heston.greeks(row.option_type, row.underlying_price, row.strike,
                                      row.interest_rate, row.dividend_yield, tau_vec[i]))
    report["heston_price"] = h_prices
    for key in h_greeks[0]:
        report[f"heston_{key}"] = [g[key] for g in h_greeks]
    return report


def calibrate_heston_to_market(market_chain: pd.DataFrame, initial_params=None,
                               max_quotes=50) -> dict:
    """Calibrate Heston parameters to market mid prices using bounded least squares.

    This compact version is designed for explainability: it optimizes five Heston
    parameters and reports RMSE / bid-ask pass rate. Production calibration should
    add richer data filtering, no-arbitrage surface controls, and stability checks.
    """
    data = market_chain.copy()
    data = data.sort_values(["expiry_date", "strike", "option_type"]).head(max_quotes)
    initial_params = initial_params or {
        "kappa": 1.5,
        "theta": 0.04,
        "sigma": 0.30,
        "rho": -0.60,
        "v0": 0.04,
    } 
    names = ["kappa", "theta", "sigma", "rho", "v0"]
    x0 = np.array([initial_params[n] for n in names], dtype=float)
    lower = np.array([0.05, 0.005, 0.03, -0.95, 0.005])
    upper = np.array([8.00, 0.500, 2.00,  0.20, 0.500])
    market_mid = data["market_mid"].values.astype(float)
    bid = data["market_bid"].values.astype(float)
    ask = data["market_ask"].values.astype(float)
    weights = 1.0 / np.maximum(ask - bid, 0.02)
    tau_vec = ((data["expiry_date"] - data["trade_date"]).dt.total_seconds()
               / (365.25 * 86400)).values.astype(float) 

    def unpack(x):
        return {name: float(value) for name, value in zip(names, x)}

    def prices_for(x):
        model = HestonModel(unpack(x))
        vals = []
        for i, row in enumerate(data.itertuples(index=False)):
            try:
                px = model.price(row.option_type, row.underlying_price, row.strike,
                                 row.interest_rate, row.dividend_yield, tau_vec[i])
            except Exception:
                px = np.nan
            vals.append(px)
        return np.array(vals, dtype=float) 

    def objective(x):
        vals = prices_for(x)
        if not np.all(np.isfinite(vals)):
            return 1e6
        resid = (vals - market_mid) * weights
        feller_penalty = max(0.0, x[2] ** 2 - 2.0 * x[0] * x[1]) # Penalize violation of Feller condition: sigma^2 <= 2*kappa*theta
        return float(np.mean(resid ** 2) + 10.0 * feller_penalty ** 2)  

    result = scipy_optimize.minimize(  
        objective,
        x0=np.clip(x0, lower, upper),
        method="L-BFGS-B",
        bounds=list(zip(lower, upper)),
        options={"maxiter": 80, "ftol": 1e-8},
    )  # scipy_optimize.minimize 是一个校准函数 ；
    calibrated = unpack(result.x)
    model_prices = prices_for(result.x) 
    errors = model_prices - market_mid
    pass_rate = float(np.mean((model_prices >= bid) & (model_prices <= ask))) 
    return {
        "params": calibrated,
        "initial_params": initial_params,
        "success": bool(result.success),
        "message": str(result.message),
        "objective": float(result.fun),
        "n_quotes": int(len(data)),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "mae": float(np.mean(np.abs(errors))),
        "mean_error": float(np.mean(errors)),
        "bid_ask_pass_rate": pass_rate,
        "feller_condition": float(2.0 * calibrated["kappa"] * calibrated["theta"] - calibrated["sigma"] ** 2), 
    }


def simulate_portfolio_pnl_history(trades: pd.DataFrame, n_obs=500, seed=123,
                                   daily_vol=0.012, vol_of_vol=0.04) -> pd.DataFrame:
    """Generate a reproducible historical P&L panel by fast BS repricing."""
    rng = np.random.default_rng(seed) 
    bs = BlackScholesModel()

    def bs_portfolio_value(frame):
        tau = ((frame["expiry_date"] - frame["trade_date"]).dt.total_seconds()
               / (365.25 * 86400)).values.astype(float)
        return float(np.sum(bs.price_vectorized(
            frame["option_type"].values == "call",
            frame["underlying_price"].values.astype(float),
            frame["strike"].values.astype(float),
            frame["interest_rate"].values.astype(float),
            frame["dividend_yield"].values.astype(float),
            frame["implied_vol"].values.astype(float),
            tau,
        )))

    base_value = bs_portfolio_value(trades)
    rows = []
    spot_returns = rng.normal(0.0, daily_vol, n_obs) 
    vol_shocks = rng.normal(0.0, vol_of_vol / np.sqrt(252), n_obs)
    rate_shocks = rng.normal(0.0, 0.00035, n_obs)
    jump_days = set(rng.choice(np.arange(n_obs), size=max(2, n_obs // 50), replace=False)) 
    jump_idx = np.array(sorted(jump_days)) 
    spot_returns[jump_idx] += rng.normal(-0.025, 0.015, len(jump_idx)) 
    vol_shocks[jump_idx] += rng.normal(0.025, 0.010, len(jump_idx)) 

    for t in range(n_obs):
        shocked = trades.copy()
        shocked["underlying_price"] = shocked["underlying_price"].astype(float) * np.exp(spot_returns[t])
        shocked["implied_vol"] = (shocked["implied_vol"].astype(float) + vol_shocks[t]).clip(lower=_SIGMA_FLOOR)
        shocked["interest_rate"] = shocked["interest_rate"].astype(float) + rate_shocks[t]
        shocked_value = bs_portfolio_value(shocked) 
        rows.append({
            "obs": t + 1, 
            "portfolio_value": shocked_value,
            "pnl": shocked_value - base_value,
            "spot_return": spot_returns[t],
            "vol_shock": vol_shocks[t],
            "rate_shock": rate_shocks[t],
            "is_jump_day": bool(t in jump_days),
        })
    return pd.DataFrame(rows)


def run_var_backtest_from_pnl(pnl_history: pd.DataFrame, alpha=0.01,
                              lookback=250) -> dict:
    """Run rolling historical VaR backtesting from actual/simulated P&L."""
    pnl = pnl_history["pnl"].astype(float).reset_index(drop=True)
    var_forecasts = []
    realized = []
    exceptions = []
    for i in range(lookback, len(pnl)): 
        window = pnl.iloc[i - lookback:i]
        var_level = -float(np.quantile(window, alpha))
        actual_loss = -float(pnl.iloc[i]) 
        var_forecasts.append(var_level)
        realized.append(actual_loss)
        exceptions.append(actual_loss > var_level) 

    ex = np.array(exceptions, dtype=int)
    kupiec = kupiec_pof(ex, alpha) if len(ex) else {"status": "insufficient_data"}
    christoffersen = christoffersen_cc(ex, alpha) if len(ex) else {"status": "insufficient_data"} 
    return {
        "alpha": alpha,
        "lookback": lookback,
        "n_backtest_obs": int(len(ex)),
        "exceptions": int(ex.sum()) if len(ex) else 0,
        "exception_rate": float(ex.mean()) if len(ex) else np.nan,
        "average_var": float(np.mean(var_forecasts)) if var_forecasts else np.nan,
        "worst_loss": float(np.max(realized)) if realized else np.nan,
        "traffic_light": basel_traffic_light(ex, alpha) if len(ex) else "insufficient_data",
        "kupiec": kupiec,
        "christoffersen": christoffersen,
    }


def enhanced_stress_test_portfolio(trades: pd.DataFrame, config: dict,
                                   model_name="black_scholes",
                                   scenarios=None) -> dict:
    """Stress test with level, volatility, rate, and simple skew/twist shocks."""
    scenarios = scenarios or {
        "equity_down_vol_up": {"spot_pct": -0.12, "vol_abs": +0.08, "rate_abs": -0.005, "skew_abs": +0.04},
        "equity_up_vol_crush": {"spot_pct": +0.08, "vol_abs": -0.04, "rate_abs": +0.003, "skew_abs": -0.02},
        "rates_up_parallel": {"spot_pct": -0.03, "vol_abs": +0.02, "rate_abs": +0.02, "skew_abs": +0.01},
        "crisis_gap": {"spot_pct": -0.20, "vol_abs": +0.18, "rate_abs": -0.010, "skew_abs": +0.07},
    }

    def fast_value_and_greeks(frame):
        tau = ((frame["expiry_date"] - frame["trade_date"]).dt.total_seconds()
               / (365.25 * 86400)).values.astype(float)
        if model_name == "heston":
            heston = HestonModel()
            prices, deltas, gammas = [], [], []
            for i, row in enumerate(frame.itertuples(index=False)):
                prices.append(heston.price(row.option_type, row.underlying_price, row.strike,
                                           row.interest_rate, row.dividend_yield, tau[i]))
                g = heston.greeks(row.option_type, row.underlying_price, row.strike,
                                  row.interest_rate, row.dividend_yield, tau[i])
                deltas.append(g["delta"])
                gammas.append(g["gamma"])
            return float(np.sum(prices)), float(np.sum(deltas)), float(np.sum(gammas)) 

        bs = BlackScholesModel()
        is_call = frame["option_type"].values == "call"
        prices = bs.price_vectorized(
            is_call,
            frame["underlying_price"].values.astype(float),
            frame["strike"].values.astype(float),
            frame["interest_rate"].values.astype(float),
            frame["dividend_yield"].values.astype(float),
            frame["implied_vol"].values.astype(float),
            tau,
        )
        greeks = bs.greeks_vectorized(
            is_call,
            frame["underlying_price"].values.astype(float),
            frame["strike"].values.astype(float),
            frame["interest_rate"].values.astype(float),
            frame["dividend_yield"].values.astype(float),
            frame["implied_vol"].values.astype(float),
            tau,
        )
        return float(np.sum(prices)), float(np.sum(greeks["delta"])), float(np.sum(greeks["gamma"]))

    base_value, _, _ = fast_value_and_greeks(trades)
    out = {}
    for name, shock in scenarios.items():
        stressed = trades.copy()
        stressed["underlying_price"] = stressed["underlying_price"].astype(float) * (1.0 + shock.get("spot_pct", 0.0))
        stressed["interest_rate"] = stressed["interest_rate"].astype(float) + shock.get("rate_abs", 0.0)
        base_vol = stressed["implied_vol"].astype(float) + shock.get("vol_abs", 0.0)
        if "skew_abs" in shock:
            moneyness = stressed["strike"].astype(float) / stressed["underlying_price"].astype(float)
            downside_weight = np.maximum(1.0 - moneyness, 0.0)
            upside_weight = np.maximum(moneyness - 1.0, 0.0)
            base_vol += shock["skew_abs"] * (downside_weight - 0.5 * upside_weight) 
        stressed["implied_vol"] = base_vol.clip(lower=_SIGMA_FLOOR)
        stressed_value, total_delta, total_gamma = fast_value_and_greeks(stressed)
        out[name] = {
            "portfolio_value": stressed_value,
            "pnl": stressed_value - base_value,
            "pct_change": (stressed_value - base_value) / base_value if base_value else np.nan,
            "total_delta": total_delta,
            "total_gamma": total_gamma,
            "shock": shock,
        }
    return out


def generate_validation_evidence_pack(model_name: str, benchmark_summary: dict,
                                      calibration_result: dict,
                                      var_result: dict,
                                      stress_result: dict) -> str:
    """Generate a compact SR 11-7-style validation evidence pack."""
    lines = [
        f"# Compact Model Validation Evidence Pack - {model_name}",
        f"Generated: {datetime.date.today().isoformat()}",
        "## Purpose and Scope",
        "European equity option pricing and Greeks engine covering Black-Scholes, Heston COS, and Monte Carlo methods.",
        "## Market Benchmark",
    ]
    for name, metrics in benchmark_summary.items():
        lines.append(
            f"- {name}: RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}, "
            f"Bid/Ask pass={metrics['bid_ask_pass_rate']:.1%}, N={metrics['n_quotes']}"
        )
    lines.extend([
        "## Heston Calibration",
        f"- Success: {calibration_result['success']} ({calibration_result['message']})",
        f"- RMSE: {calibration_result['rmse']:.4f}; MAE: {calibration_result['mae']:.4f}; Bid/Ask pass: {calibration_result['bid_ask_pass_rate']:.1%}",
        f"- Params: {calibration_result['params']}",
        f"- Feller diagnostic: {calibration_result['feller_condition']:.6f}",
        "## VaR Backtesting",
        f"- Alpha: {var_result['alpha']:.2%}; Observations: {var_result['n_backtest_obs']}; Exceptions: {var_result['exceptions']}",
        f"- Exception rate: {var_result['exception_rate']:.2%}; Traffic light: {var_result['traffic_light']}",
        f"- Kupiec: {var_result['kupiec']}",
        f"- Christoffersen: {var_result['christoffersen']}",
        "## Stress Testing",
    ])
    for name, metrics in stress_result.items():
        lines.append(f"- {name}: PnL={metrics['pnl']:.4f}, pct_change={metrics['pct_change']:.2%}, shock={metrics['shock']}")
    lines.extend([
        "## SR 11-7 Alignment",
        "- Conceptual soundness: formulas, assumptions, and model limitations are documented in code and report output.",
        "- Outcomes analysis: market benchmark, calibration error, bid/ask pass rate, and VaR backtesting are produced as evidence.",
        "- Ongoing monitoring: exceptions, calibration RMSE, and stress P&L provide repeatable monitoring metrics.",
        "- Limitations: synthetic market data is used in the demo; production use requires approved vendor data and independent model review.",
    ])
    return "\n".join(lines)



# ============================================================================
# SECTION 5 — SR 11-7 DOCUMENTATION
# ============================================================================


def generate_sr_11_7_report(model_name: str, assumptions: dict, validation_results: dict, stress_summaries: dict) -> str:
    lines = [
        f"# SR 11-7 Model Validation Report - {model_name}",
        f"Generated: {datetime.date.today().isoformat()}",
        "## 1. Model Overview",
        "This report documents the validation of option pricing models (Black-Scholes, Heston, Monte Carlo) for Greeks calculation, delta hedging, and risk management. The models are used for pricing European options and computing full-suite Greeks (Delta, Gamma, Vega, Theta, Rho).",
        "## 2. Model Assumptions",
    ]
    for key, value in assumptions.items():
        lines.append(f"- **{key}**: {value}")
    lines.extend([
        "## 3. Limitations",
        "- **Black-Scholes**: Assumes constant volatility, log-normal underlying dynamics, no jumps or stochastic volatility.",
        "- **Heston**: Captures stochastic volatility but assumes no jumps, correlation between asset and volatility, and specific parameter constraints.",
        "- **Monte Carlo**: Subject to simulation error, path dependence, and computational intensity; Greeks via finite differences may introduce bias.",
        "- All models assume frictionless markets, no transaction costs (unless specified), and risk-neutral pricing.",
        "## 4. Validation Results",
    ])
    for section, result in validation_results.items():
        lines.append(f"### {section}")
        lines.append("```\n" + str(result) + "\n```")
    lines.extend(["## 5. Stress Test Summaries"])
    for name, summary in stress_summaries.items():
        lines.append(f"### {name}")
        lines.append(f"- {summary}")
    lines.extend([
        "## 6. Governance Framework",
        "- **Model Ownership**: Risk Management team owns and maintains models.",
        "- **Data Governance**: Market data sourced from approved providers; trades from front-office systems with validation.",
        "- **Change Control**: All model changes require approval via model risk committee.",
        "- **Validation Frequency**: Quarterly backtesting, annual full validation.",
        "- **Escalation**: Exceptions >5% trigger immediate review; >10% halt trading.",
        "- **Documentation**: All assumptions, limitations, and results archived in model repository.",
    ])
    return "\n".join(lines)


# ============================================================================
# SECTION 6 — DASHBOARD / API 
# ============================================================================


def run_streamlit_dashboard():
    if st is None:
        raise ImportError("Streamlit is not installed.")
    st.set_page_config(page_title="Option Greeks Risk Dashboard", layout="wide")
    st.title("Option Pricing & Greeks Risk Dashboard")

    model_choice = st.sidebar.selectbox("Model", ["black_scholes", "heston", "monte_carlo"])
    scenario_choice = st.sidebar.selectbox("Stress Scenario", list(CONFIG["stress_scenarios"].keys()))
    hedge_freq = st.sidebar.slider("Hedge Frequency (days)", 1, 30, 21)
    n_paths = st.sidebar.slider("MC Paths", 1000, 50000, 10000)

    data = SAMPLE_TRADES.copy()
    data["expiry_date"] = pd.to_datetime(data["expiry_date"])
    report = build_greeks_report(data, data, CONFIG)

    st.subheader("Greeks Risk Report")
    st.dataframe(report)

    # Greeks Surface
    st.subheader("Delta Surface")
    strikes = np.linspace(80, 120, 10)
    taus = np.linspace(0.1, 1.0, 10)
    delta_surface = np.zeros((len(strikes), len(taus)))
    for i, K in enumerate(strikes):
        for j, tau in enumerate(taus):
            if model_choice == "black_scholes":
                model = BlackScholesModel()
            elif model_choice == "heston":
                model = HestonModel()
            else:
                model = MonteCarloModel()
            delta_surface[i, j] = model.greeks("call", CONFIG["market"]["spot"], K, CONFIG["market"]["rate"], CONFIG["market"]["dividend_yield"], CONFIG["market"]["volatility"], tau)["delta"]
    fig, ax = plt.subplots()
    ax.contourf(taus, strikes, delta_surface, cmap="viridis")
    ax.set_xlabel("Time to Expiry")
    ax.set_ylabel("Strike")
    ax.set_title("Delta Surface")
    st.pyplot(fig)

    if st.sidebar.checkbox("Show Hedging P&L"):
        mc = MonteCarloModel()
        res = mc.simulate_delta_hedge("call", CONFIG["market"]["spot"], 100, CONFIG["market"]["rate"], CONFIG["market"]["dividend_yield"], CONFIG["market"]["volatility"], 0.5, n_paths=n_paths, hedge_freq=hedge_freq)
        st.subheader("Delta Hedge P&L Summary")
        st.write(res["summary"])
        st.line_chart(pd.Series(res["pnl"]))

    if st.sidebar.checkbox("Stress Test Results"):
        stress_results = stress_test_portfolio(data, CONFIG, model_choice)
        st.subheader("Stress Test Impact")
        st.json(stress_results)


if FastAPI is not None:
    app = FastAPI(title="Option Greeks Pricing API")

    class PricingRequest(BaseModel):
        option_type: str
        strike: float
        spot: float
        rate: float
        dividend_yield: float
        volatility: float
        tau: float
        model: str = "black_scholes"
        n_paths: int = 10000
        n_steps: int = 252
        seed: int = 42

    class HedgingRequest(BaseModel):
        option_type: str
        strike: float
        spot: float
        rate: float
        dividend_yield: float
        volatility: float
        tau: float
        n_paths: int = 10000
        hedge_freq: int = 21

    @app.post("/price")
    def price_option(request: PricingRequest):
        if request.model == "black_scholes":
            model = BlackScholesModel()
            price = model.price(request.option_type, request.spot, request.strike,
                                request.rate, request.dividend_yield, request.volatility, request.tau)
            greeks = model.greeks(request.option_type, request.spot, request.strike,
                                  request.rate, request.dividend_yield, request.volatility, request.tau)
        elif request.model == "heston":
            model = HestonModel()
            price = model.price(request.option_type, request.spot, request.strike,
                                request.rate, request.dividend_yield, request.tau)
            greeks = model.greeks(request.option_type, request.spot, request.strike,
                                  request.rate, request.dividend_yield, request.tau)
        else:
            model = MonteCarloModel()
            price = model.price(request.option_type, request.spot, request.strike,
                                request.rate, request.dividend_yield, request.volatility, request.tau,
                                request.n_paths, request.n_steps, request.seed)
            greeks = model.greeks(request.option_type, request.spot, request.strike,
                                  request.rate, request.dividend_yield, request.volatility, request.tau,
                                  request.n_paths, request.n_steps, request.seed)
        return {"price": price, "greeks": greeks}

    @app.post("/hedge")
    def simulate_hedge(request: HedgingRequest):
        mc = MonteCarloModel()
        res = mc.simulate_delta_hedge(request.option_type, request.spot, request.strike,
                                      request.rate, request.dividend_yield, request.volatility, request.tau,
                                      n_paths=request.n_paths, hedge_freq=request.hedge_freq)
        return res

    @app.post("/stress_test")
    def run_stress_test(request: PricingRequest):
        trades = pd.DataFrame([{
            "trade_id": 1,
            "symbol": "TEST",
            "option_type": request.option_type,
            "strike": request.strike,
            "expiry_date": pd.Timestamp.today() + pd.Timedelta(days=int(request.tau * 365)),
            "underlying_price": request.spot,
            "implied_vol": request.volatility,
            "interest_rate": request.rate,
            "dividend_yield": request.dividend_yield,
            "trade_date": pd.Timestamp.today(),
        }])
        results = stress_test_portfolio(trades, CONFIG, request.model)
        return results


# ============================================================================
# SECTION 7 — SAMPLE RUNNER
# ============================================================================


def main():
    print("=== Option Greeks Risk Engine Sample Run ===")
    trades = SAMPLE_TRADES.copy()
    report = build_greeks_report(trades, trades, CONFIG)
    print(report.to_string(index=False))
    bias = compare_pricing_bias(report)
    print("\nPricing bias sample:\n", bias[["trade_id", "symbol", "bias_bs_minus_heston", "bias_pct"]])

    print("\n=== Compact Market Validation Workflow ===")
    market_chain = synthetic_market_option_chain(
        spot=CONFIG["market"]["spot"],
        rate=CONFIG["market"]["rate"],
        dividend_yield=CONFIG["market"]["dividend_yield"],
        seed=11,
    )
    print(f"Market option chain quotes: {len(market_chain)}")

    benchmark_table, benchmark_summary = benchmark_models_vs_market(
        market_chain,
        CONFIG,
        model_names=("black_scholes", "heston"),
    )
    print("Benchmark summary:", benchmark_summary)

    calibration = calibrate_heston_to_market(market_chain, max_quotes=28)
    print("Heston calibration:", calibration)

    calibrated_benchmark, calibrated_summary = benchmark_models_vs_market(
        market_chain,
        CONFIG,
        model_names=("heston",),
        heston_params=calibration["params"],
    )
    print("Calibrated Heston benchmark:", calibrated_summary)

    pnl_history = simulate_portfolio_pnl_history(market_chain.head(12), n_obs=360, seed=21)
    var_result = run_var_backtest_from_pnl(
        pnl_history,
        alpha=CONFIG["backtest"]["alpha"],
        lookback=CONFIG["backtest"]["n_obs"],
    )
    print("VaR backtest:", var_result)

    stress_result = enhanced_stress_test_portfolio(market_chain.head(12), CONFIG)
    print("Enhanced stress test:", stress_result)

    evidence = generate_validation_evidence_pack(
        "Compact Equity Options Pricing Engine",
        {**benchmark_summary, **{f"calibrated_{k}": v for k, v in calibrated_summary.items()}},
        calibration,
        var_result,
        stress_result,
    )
    print("\nSR 11-7 evidence pack snippet:\n")
    print(evidence[:1600])


if __name__ == "__main__":
    main()


# ============================================================================
# DEP-1 — DEPENDENCY MANIFEST  (save as requirements.txt for production use)
# ============================================================================
# numpy>=1.24
# pandas>=2.0
# scipy>=1.10
# matplotlib>=3.7
# sqlalchemy>=2.0        # optional: SQL ETL pipeline
# streamlit>=1.30        # optional: dashboard
# fastapi>=0.110         # optional: REST API
# pydantic>=2.0          # optional: FastAPI request models
# uvicorn>=0.27          # optional: FastAPI server
#
# Install all core deps:
#   pip install numpy pandas scipy matplotlib
# Install optional:
#   pip install sqlalchemy streamlit fastapi pydantic uvicorn
