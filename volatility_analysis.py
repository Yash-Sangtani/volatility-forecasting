#!/usr/bin/env python3

import os
import warnings
from dataclasses import dataclass
from typing import Dict, Tuple, Optional
import time
import random
import yfinance as yf
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from scipy.stats import skew, kurtosis

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox

from arch import arch_model
from arch.unitroot import ADF, KPSS, PhillipsPerron

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.figsize": (10, 5), "axes.grid": True})

# --------- Configuration ---------
TWO_YEARS_TRADING_DAYS = 252 * 2

TICKERS: Dict[str, str] = {
    # If you meant a different listing, edit these symbols
    "IFCI Ltd": "IFCI.BO",          # IFCI Ltd (India) — user wrote IFCCI; assumed IFCI
    "Colgate Palmolive Ltd": "COLPAL.BO",  # Colgate-Palmolive (India)
    "AUD/USD": "AUDUSD=X",
    "USD/CAD": "CAD=X",
}

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------- Utilities ---------

def fetch_prices(ticker: str, period: str = "2y") -> pd.Series:
    """Fetch daily adjusted close prices for the given period."""
    df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker}. Check the symbol or network.")
    price = df["Close"].dropna()
    # Ensure strictly increasing date index
    price = price[~price.index.duplicated(keep="last")].sort_index()
    return price


def log_returns(price: pd.Series) -> pd.Series:
    r = np.log(price).diff().dropna()
    r.name = "log_return"
    return r


def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


@dataclass
class ARMAResult:
    order: Tuple[int, int]
    model_summary: str
    residuals: pd.Series


# --------- Analysis Functions ---------

def summary_statistics(r: pd.Series) -> pd.Series:
    stats = pd.Series({
        "mean": r.mean(),
        "variance": r.var(ddof=1),
        "skewness": skew(r, bias=False),
        # kurtosis(excess=True) returns excess; set fisher=False for Pearson (3 = normal)
        "kurtosis_excess": kurtosis(r, fisher=True, bias=False),
        "kurtosis_pearson": kurtosis(r, fisher=False, bias=False),
    })
    return stats


def stationarity_tests(r: pd.Series) -> pd.DataFrame:
    """Run ADF, KPSS, and PP on returns."""
    # Drop any NaNs strictly
    r = r.dropna()

    adf = ADF(r)
    kpss = KPSS(r)
    pp = PhillipsPerron(r)

    results = pd.DataFrame({
        "test": ["ADF", "KPSS", "PP"],
        "statistic": [adf.stat, kpss.stat, pp.stat],
        "pvalue": [adf.pvalue, kpss.pvalue, pp.pvalue],
        "lag/lagtrunc": [adf.lags, kpss.lags, pp.lags],
        "critical_1%": [adf.critical_values.get("1%"), kpss.critical_values.get("1%"), pp.critical_values.get("1%")],
        "critical_5%": [adf.critical_values.get("5%"), kpss.critical_values.get("5%"), pp.critical_values.get("5%")],
        "critical_10%": [adf.critical_values.get("10%"), kpss.critical_values.get("10%"), pp.critical_values.get("10%")],
    })
    return results


def plot_series(r: pd.Series, outdir: str, title_prefix: str):
    # Returns plot
    ax = r.plot()
    ax.set_title(f"{title_prefix} — Daily Log Returns")
    ax.set_xlabel("Date")
    ax.set_ylabel("Return")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{title_prefix}_returns.png"))
    plt.close()

    # Abs returns and squared returns for volatility clustering
    (r.abs()).plot()
    plt.title(f"{title_prefix} — |Returns|")
    plt.xlabel("Date"); plt.ylabel("|Return|")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{title_prefix}_abs_returns.png"))
    plt.close()

    (r ** 2).plot()
    plt.title(f"{title_prefix} — Squared Returns")
    plt.xlabel("Date"); plt.ylabel("Return^2")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{title_prefix}_squared_returns.png"))
    plt.close()


def plot_acf_pacf(r: pd.Series, outdir: str, title_prefix: str, lags: int = 40):
    fig_acf = plot_acf(r.dropna(), lags=lags)
    plt.title(f"{title_prefix} — ACF of Returns")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{title_prefix}_acf_returns.png"))
    plt.close(fig_acf)

    fig_pacf = plot_pacf(r.dropna(), lags=lags, method="ywm")
    plt.title(f"{title_prefix} — PACF of Returns")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{title_prefix}_pacf_returns.png"))
    plt.close(fig_pacf)

    # Also for squared returns
    fig_acf2 = plot_acf((r ** 2).dropna(), lags=lags)
    plt.title(f"{title_prefix} — ACF of Squared Returns")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{title_prefix}_acf_squared.png"))
    plt.close(fig_acf2)

    fig_pacf2 = plot_pacf((r ** 2).dropna(), lags=lags, method="ywm")
    plt.title(f"{title_prefix} — PACF of Squared Returns")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{title_prefix}_pacf_squared.png"))
    plt.close(fig_pacf2)


def auto_arma(r: pd.Series, max_p: int = 3, max_q: int = 3) -> Tuple[Tuple[int, int], Optional[ARIMA]]:
    """Grid-search ARMA(p,q) by AIC on returns."""
    best_aic = np.inf
    best_order = (0, 0)
    best_model = None

    y = r.dropna()
    for p in range(0, max_p + 1):
        for q in range(0, max_q + 1):
            if p == 0 and q == 0:
                continue
            try:
                model = ARIMA(y, order=(p, 0, q))
                res = model.fit()
                if res.aic < best_aic:
                    best_aic = res.aic
                    best_order = (p, q)
                    best_model = res
            except Exception:
                continue

    return best_order, best_model


def fit_arma(r: pd.Series, outdir: str, title_prefix: str, max_p: int = 3, max_q: int = 3) -> ARMAResult:
    order, model = auto_arma(r, max_p=max_p, max_q=max_q)
    if model is None:
        # fallback: AR(1)
        res = ARIMA(r.dropna(), order=(1, 0, 0)).fit()
        order = (1, 0)
    else:
        res = model

    # Save model summary
    summ = res.summary().as_text()
    with open(os.path.join(outdir, f"{title_prefix}_ARMA_summary.txt"), "w") as f:
        f.write(summ)

    # Residuals
    residuals = pd.Series(res.resid, index=res.model.endog_names and r.dropna().index)
    residuals.name = "et"
    residuals.to_csv(os.path.join(outdir, f"{title_prefix}_residuals.csv"))

    # Ljung-Box on residuals
    lb = acorr_ljungbox(residuals.dropna(), lags=[10, 20], return_df=True)
    lb.to_csv(os.path.join(outdir, f"{title_prefix}_ljungbox.csv"))

    # Plot residuals
    residuals.plot()
    plt.title(f"{title_prefix} — ARMA Residuals (e_t)")
    plt.xlabel("Date"); plt.ylabel("e_t")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{title_prefix}_arma_residuals.png"))
    plt.close()

    return ARMAResult(order=order, model_summary=summ, residuals=residuals)


def arch_lm_test(residuals: pd.Series, lags: int = 12) -> pd.DataFrame:
    """ARCH-LM test on residuals.^"""
    # het_arch returns (LM stat, LM pvalue, F stat, F pvalue)
    lm_stat, lm_p, f_stat, f_p = het_arch(residuals.dropna(), nlags=lags)
    return pd.DataFrame({
        "LM_stat": [lm_stat],
        "LM_pvalue": [lm_p],
        "F_stat": [f_stat],
        "F_pvalue": [f_p],
        "lags": [lags],
    })


def fit_garch_variants(r: pd.Series, arma_order: Tuple[int, int], outdir: str, title_prefix: str):
    """Fit two GARCH approaches and save summaries.
    1) On ARMA residuals (mean='Zero').
    2) Joint estimation on returns with mean='ARX' (AR part only), lags=arma_order[0].
    """
    # Scale to percent to help optimizer stability
    y = r.dropna() * 100

    # (1) GARCH on returns with mean='Zero' as a baseline
    garch1 = arch_model(y, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
    garch1_res = garch1.fit(disp="off")
    with open(os.path.join(outdir, f"{title_prefix}_GARCH11_zero_mean.txt"), "w") as f:
        f.write(str(garch1_res.summary()))

    # (2) ARX-GARCH using AR lags from ARMA's p
    p = arma_order[0] if arma_order else 0
    if p > 0:
        garch2 = arch_model(y, mean='ARX', lags=p, vol='GARCH', p=1, q=1, dist='normal')
    else:
        garch2 = arch_model(y, mean='Constant', vol='GARCH', p=1, q=1, dist='normal')
    garch2_res = garch2.fit(disp="off")
    with open(os.path.join(outdir, f"{title_prefix}_GARCH11_with_mean.txt"), "w") as f:
        f.write(str(garch2_res.summary()))

    # Save conditional variance plot
    for label, res in [("zero_mean", garch1_res), ("with_mean", garch2_res)]:
        cond_var = res.conditional_volatility
        cond_var.plot()
        plt.title(f"{title_prefix} — Conditional Volatility ({label})")
        plt.xlabel("Date"); plt.ylabel("%")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"{title_prefix}_cond_vol_{label}.png"))
        plt.close()


# --------- Main driver ---------

def analyze_asset(human_name: str, symbol: str):
    print(f"\n=== {human_name} ({symbol}) ===")
    outdir = os.path.join(OUTPUT_DIR, human_name.replace("/", "-").replace(" ", "_"))
    ensure_dir(outdir)

    # 1) Fetch prices and 2) returns
    price = fetch_prices(symbol, period="2y")
    r = log_returns(price)

    # Save raw data
    price.to_csv(os.path.join(outdir, f"{human_name}_price.csv"))
    r.to_csv(os.path.join(outdir, f"{human_name}_log_returns.csv"))

    # 3) Plots
    plot_series(r, outdir, human_name)

    # 4) ACF/PACF
    plot_acf_pacf(r, outdir, human_name)

    # 5) Stationarity tests
    stat_df = stationarity_tests(r)
    stat_df.to_csv(os.path.join(outdir, f"{human_name}_stationarity_tests.csv"), index=False)

    # 6) Summary stats
    stats = summary_statistics(r)
    stats.to_csv(os.path.join(outdir, f"{human_name}_summary_stats.csv"), header=False)

    # 7) ARMA model for mean
    arma_res = fit_arma(r, outdir, human_name, max_p=3, max_q=3)
    print(f"Selected ARMA order (p,q) = {arma_res.order}")

    # 8) ARCH-LM on residuals
    lm = arch_lm_test(arma_res.residuals, lags=12)
    lm.to_csv(os.path.join(outdir, f"{human_name}_arch_lm.csv"), index=False)
    print("ARCH-LM p-value:", lm.loc[0, "LM_pvalue"])  # quick console check

    # 9) GARCH(1,1) specs
    fit_garch_variants(r, arma_res.order, outdir, human_name)


if __name__ == "__main__":
    print("Starting 2-year daily volatility analysis...\n")
    for name, sym in TICKERS.items():
        try:
            analyze_asset(name, sym)
        except Exception as e:
            print(f"[WARN] Skipping {name} ({sym}) due to error: {e}")
    print("\nAll done. Check the ./outputs folder for results and plots.")

