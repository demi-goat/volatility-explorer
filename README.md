# volatility-explorer

Python scripts for exploring stock market volatility, including the Ghana Stock Exchange Composite Index (GSE-CI).

## Report: GSE Composite Index, June 2021 to May 2026

**Data:** 60 month-end values (59 monthly log returns) from GSE monthly market reports. The index rose from 2,643.67 to 14,354.79.

**Estimates from Geometric Brownian Motion (GBM), per year**

| Data used | Drift | Volatility |
|---|---|---|
| All 59 returns | 37.0% | 22.7% |
| All returns except February 2026 | 29.1% | 17.1% |
| Training period, June 2021 to May 2025 (47 returns) | 22.8% | 16.1% |

**Forecast test, June 2025 to May 2026** (model fitted on the training period only)

| Measure | GBM | No-change benchmark |
|---|---|---|
| Mean absolute percentage error | 25.07% | 32.74% |

The GBM 95% prediction intervals contained the actual index in only 5 of 12 months.

**Findings**

- February 2026 was exceptional: the index rose about 43% in one month.
- Volatility was not constant. The 12-month rolling figure ranged from about 6% to 36% per year.
- GBM beat the no-change benchmark, but its constant volatility understated the uncertainty. Treat it as a baseline.

![GSE volatility](gse_volatility.png)

## Simulated market

`volatility_explorer.py` simulates calm and turbulent periods and fits a GARCH(1,1) model. This data is made up.

![Simulated market](volatility.png)

## Files

- `gse_volatility.py`: GSE index returns, GBM estimates (first two rows above) and rolling volatility
- `gse_ci_monthly.csv`: month-end index values
- `volatility_explorer.py`: simulated market

The training-period estimates and forecast test come from the accompanying dissertation analysis; these scripts do not reproduce them.

## Run

    pip install numpy scipy matplotlib
    python volatility_explorer.py
    python gse_volatility.py

## Forecast lab

`index.html` is an interactive dashboard comparing GBM, GARCH(1,1) and jump-diffusion forecasts. Open it in a browser. In Codespaces, run `python -m http.server 8000` and open the forwarded port.
