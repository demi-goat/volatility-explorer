"""Volatility explorer: simulate calm/turbulent markets, fit GARCH(1,1), plot.
The data is SIMULATED. It is not Ghana Stock Exchange data."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

rng = np.random.default_rng(42)          # change the seed for a new market

# 1. Simulate daily returns: calm -> turbulent -> calm
true_vol = np.concatenate([np.full(400, 0.007), np.full(200, 0.022), np.full(400, 0.009)])
returns = rng.normal(0.0003, true_vol)
price = 100 * np.exp(np.cumsum(returns))

# 2. Fit GARCH(1,1): var_t = omega + alpha*e_{t-1}^2 + beta*var_{t-1}
e = returns - returns.mean()

def variance(params):
    omega, alpha, beta = params
    v = np.empty_like(e)
    v[0] = e.var()
    for t in range(1, len(e)):
        v[t] = omega + alpha * e[t-1]**2 + beta * v[t-1]
    return v

def neg_loglik(params):
    if params[1] + params[2] >= 0.9999:
        return 1e10
    v = variance(params)
    return 0.5 * np.sum(np.log(2*np.pi*v) + e**2 / v)

fit = minimize(neg_loglik, [e.var()*0.05, 0.08, 0.90], method="L-BFGS-B",
               bounds=[(1e-9, 1e-2), (0, 1), (0, 1)])
omega, alpha, beta = fit.x
vol = np.sqrt(variance(fit.x))
constant_vol = e.std()                   # what GBM assumes

print(f"omega={omega:.2e}  alpha={alpha:.3f}  beta={beta:.3f}  persistence={alpha+beta:.3f}")
print(f"Constant (GBM) daily volatility: {constant_vol:.2%}")
for name, s in [("Calm 1", slice(0, 400)), ("Turbulent", slice(400, 600)), ("Calm 2", slice(600, 1000))]:
    print(f"{name:10s} true={true_vol[s].mean():.2%}  GARCH={vol[s].mean():.2%}")

# 3. Plot
fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
ax[0].plot(price, color="#1f4e79"); ax[0].set_title("Price (simulated)")
ax[1].plot(returns*100, color="#555555", lw=0.7); ax[1].set_title("Daily returns (%)")
ax[2].plot(vol*100, color="#c0504d", label="GARCH estimate")
ax[2].plot(true_vol*100, color="black", ls="--", label="True volatility")
ax[2].axhline(constant_vol*100, color="#1f4e79", ls=":", label="Constant (GBM)")
ax[2].set_title("Daily volatility (%)"); ax[2].set_xlabel("Trading day"); ax[2].legend()
for a in ax:
    a.axvspan(400, 600, color="orange", alpha=0.12)
plt.tight_layout()
plt.savefig("volatility.png", dpi=150)
