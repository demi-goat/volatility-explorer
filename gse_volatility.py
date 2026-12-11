"""GSE Composite Index: monthly returns, GBM estimates and 12-month rolling volatility.
Needs gse_ci_monthly.csv in the same folder."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

with open("gse_ci_monthly.csv") as f:
    rows = list(csv.DictReader(f))
dates = [datetime.strptime(r["Date"][:7], "%Y-%m") for r in rows]
price = np.array([float(r["GSE_CI"]) for r in rows])
r = np.diff(np.log(price))                      # monthly log returns

def gbm(x):
    sigma = x.std(ddof=1) * np.sqrt(12)         # annual volatility
    mu = x.mean() * 12 + 0.5 * sigma**2         # annual drift
    return mu, sigma

mu, sigma = gbm(r)
print(f"{len(price)} months, {len(r)} returns")
print(f"All data:         drift={mu:.1%}  volatility={sigma:.1%} per year")
big = np.argmax(np.abs(r))
mu2, sigma2 = gbm(np.delete(r, big))
print(f"Without {dates[big+1]:%b %Y} ({r[big]:+.1%} log return): drift={mu2:.1%}  volatility={sigma2:.1%}")

roll = [r[i-11:i+1].std(ddof=1) * np.sqrt(12) for i in range(11, len(r))]

fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
ax[0].plot(dates, price, color="#1f4e79"); ax[0].set_title("GSE Composite Index (month-end)")
ax[1].bar(dates[1:], r*100, width=22, color="#555555"); ax[1].set_title("Monthly log returns (%)")
ax[2].plot(dates[12:], np.array(roll)*100, color="#c0504d", label="12-month rolling")
ax[2].axhline(sigma*100, color="#1f4e79", ls=":", label="Whole period (GBM)")
ax[2].set_title("Annualised volatility (%)"); ax[2].legend()
ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout()
plt.savefig("gse_volatility.png", dpi=150)
