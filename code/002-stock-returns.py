#!/usr/bin/env python3
"""
WEEK 2 - Returns: Simple, Log, Cumulative and Annualized
========================================================
Learning goals
  * Compute simple (arithmetic) and log (continuously compounded) returns.
  * Build a growth-of-$1 (cumulative return) series.
  * Annualize return (CAGR) and volatility correctly.
  * Study the return distribution: mean, std, skewness, excess kurtosis, fat tails.
  * Produce a calendar (year x month) return table and rolling 1-year returns.

Run
  python code/002-stock-returns.py --ticker AAPL
  python code/002-stock-returns.py --ticker TSLA --offline
"""
import argparse
import os
import zlib
from datetime import date

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(os.getcwd())))
OUT_DIR = os.path.join(ROOT, "outputs", "week02")
TRADING_DAYS = 252


def synthetic_ohlcv(ticker, start, end):
    idx = pd.bdate_range(start, end, name="Date")
    rng = np.random.default_rng(zlib.crc32(ticker.encode()))
    n = len(idx)
    mu, sigma = rng.uniform(0.05, 0.20) / 252, rng.uniform(0.18, 0.40) / np.sqrt(252)
    # Student-t shocks give fat tails like real markets
    shocks = rng.standard_t(df=4, size=n) / np.sqrt(2)
    close = rng.uniform(50, 300) * np.exp(np.cumsum(mu - 0.5 * sigma**2 + sigma * shocks))
    open_ = close * np.exp(rng.normal(0, sigma / 3, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, sigma / 2, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, sigma / 2, n)))
    vol = rng.lognormal(16, 0.4, n).astype(np.int64)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low,
                         "Close": close, "Volume": vol}, index=idx)


def load_prices(ticker, start, end, offline=False):
    if not offline:
        try:
            import yfinance as yf
            df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
            if df is not None and not df.empty:
                df.index = pd.to_datetime(df.index).tz_localize(None)
                df.index.name = "Date"
                return df[["Open", "High", "Low", "Close", "Volume"]], "yfinance"
            print(f"[warn] yfinance returned no rows for {ticker}.")
        except Exception as exc:
            print(f"[warn] yfinance failed for {ticker}: {exc}")
    print(f"[info] Using SYNTHETIC data for {ticker} (practice mode).")
    return synthetic_ohlcv(ticker, start, end), "synthetic"


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def normal_pdf(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


def main():
    p = argparse.ArgumentParser(description="Week 2: returns")
    p.add_argument("--ticker", default="AAPL")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default=date.today().isoformat())
    p.add_argument("--offline", action="store_true")
    args, _ = p.parse_known_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    ticker = args.ticker.upper()

    df, source = load_prices(ticker, args.start, args.end, args.offline)
    price = df["Close"]

    section("1. Simple vs log returns")
    simple = price.pct_change().dropna()                 # R_t = P_t / P_{t-1} - 1
    logret = np.log(price / price.shift(1)).dropna()     # r_t = ln(P_t / P_{t-1})
    comp = pd.DataFrame({"Close": price, "simple": simple, "log": logret}).dropna().head(6)
    print(comp.round(5))
    print("\nIdentity check: exp(sum(log returns)) - 1 == prod(1 + simple) - 1")
    print(f"  {np.expm1(logret.sum()):.6f}  vs  {(1 + simple).prod() - 1:.6f}")

    section("2. Cumulative return (growth of $1)")
    growth = (1 + simple).cumprod()
    total = growth.iloc[-1] - 1
    years = (price.index[-1] - price.index[0]).days / 365.25
    cagr = growth.iloc[-1] ** (1 / years) - 1
    print(f"Period: {price.index[0].date()} -> {price.index[-1].date()}  ({years:.2f} years)")
    print(f"Total return : {total:8.2%}")
    print(f"CAGR         : {cagr:8.2%}   (geometric, the return you actually earned per year)")
    print(f"Arith. mean  : {simple.mean() * TRADING_DAYS:8.2%}   (mean daily x 252, always >= CAGR)")

    section("3. Volatility and distribution statistics")
    vol_d = simple.std()
    vol_a = vol_d * np.sqrt(TRADING_DAYS)
    skew = simple.skew()
    kurt = simple.kurt()                                 # pandas gives EXCESS kurtosis
    print(f"Daily volatility      : {vol_d:.4%}")
    print(f"Annualized volatility : {vol_a:.2%}   (daily std x sqrt(252))")
    print(f"Skewness              : {skew:.3f}  (<0 means a longer left tail)")
    print(f"Excess kurtosis       : {kurt:.3f}  (>0 means fatter tails than normal)")
    z = (simple - simple.mean()) / vol_d
    print(f"Days beyond 3 std devs: {int((z.abs() > 3).sum())} actual vs "
          f"{len(z) * 0.0027:.1f} expected under a normal distribution")
    print("\nBest 5 days:\n", simple.nlargest(5).map("{:.2%}".format))
    print("Worst 5 days:\n", simple.nsmallest(5).map("{:.2%}".format))

    section("4. Returns at different frequencies")
    for label, rule in [("Weekly", "W-FRI"), ("Monthly", "ME"), ("Yearly", "YE")]:
        r = price.resample(rule).last().pct_change().dropna()
        print(f"{label:<8} mean={r.mean():7.2%}  std={r.std():7.2%}  "
              f"%positive={(r > 0).mean():6.1%}  n={len(r)}")

    section("5. Calendar table of monthly returns (%)")
    monthly = price.resample("ME").last().pct_change().dropna()
    table = pd.DataFrame({"Year": monthly.index.year, "Month": monthly.index.month,
                          "Ret": monthly.values * 100})
    cal = table.pivot(index="Year", columns="Month", values="Ret")
    cal.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug",
                   "Sep", "Oct", "Nov", "Dec"][: len(cal.columns)]
    yearly = price.resample("YE").last().pct_change() * 100
    yearly.index = yearly.index.year
    cal["Year%"] = yearly
    print(cal.round(1).to_string())
    cal.round(2).to_csv(os.path.join(OUT_DIR, f"{ticker}_calendar_returns.csv"))

    section("6. Charts")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes[0, 0].plot(growth.index, growth, lw=1.2)
    axes[0, 0].set_title(f"{ticker}: growth of $1 ({source})")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].hist(simple, bins=100, density=True, alpha=0.6, label="actual")
    xs = np.linspace(simple.min(), simple.max(), 400)
    axes[0, 1].plot(xs, normal_pdf(xs, simple.mean(), vol_d), "r-", label="normal fit")
    axes[0, 1].set_title("Daily return distribution vs normal")
    axes[0, 1].legend()

    roll = price.pct_change(TRADING_DAYS).dropna()
    axes[1, 0].plot(roll.index, roll * 100, lw=1)
    axes[1, 0].axhline(0, color="k", lw=0.7)
    axes[1, 0].set_title("Rolling 1-year return (%)")
    axes[1, 0].grid(alpha=0.3)

    im = axes[1, 1].imshow(cal.drop(columns="Year%").values, cmap="RdYlGn",
                           aspect="auto", vmin=-15, vmax=15)
    axes[1, 1].set_yticks(range(len(cal.index)), cal.index)
    axes[1, 1].set_xticks(range(len(cal.columns) - 1), cal.columns[:-1], fontsize=8)
    axes[1, 1].set_title("Monthly returns heatmap (%)")
    fig.colorbar(im, ax=axes[1, 1])
    fig.tight_layout()
    path = os.path.join(OUT_DIR, f"{ticker}_returns_dashboard.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("Saved:", path)


if __name__ == "__main__":
    main()

