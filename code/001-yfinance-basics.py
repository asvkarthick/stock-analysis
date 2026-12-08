#!/usr/bin/env python3
"""
WEEK 1 - Getting Started: yfinance Basics and Market Data
==========================================================
Learning goals
  * Understand what yfinance is and where its data comes from (Yahoo Finance).
  * Use the two main entry points: yf.Ticker(...) and yf.download(...).
  * Read company metadata (info / fast_info).
  * Download OHLCV price history with different periods and intervals.
  * Inspect, clean, resample and save market data.

Run
  python code/001_yfinance_basics.py --ticker AAPL
  python code/001_yfinance_basics.py --ticker MSFT --start 2020-01-01
  python code/001_yfinance_basics.py --offline        # no internet needed

Outputs are written to  outputs/week01/
"""
import argparse
import os
import zlib
from datetime import date

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save charts to files (works on servers too)
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(os.getcwd())))
OUT_DIR = os.path.join(ROOT, "outputs", "week01")


# ----------------------------------------------------------------------------
# Data helpers (every weekly script is standalone, so each carries its own copy)
# ----------------------------------------------------------------------------
def synthetic_ohlcv(ticker, start, end):
    """Realistic fake OHLCV data (geometric Brownian motion) for offline practice."""
    idx = pd.bdate_range(start, end, name="Date")
    rng = np.random.default_rng(zlib.crc32(ticker.encode()))
    n = len(idx)
    mu, sigma = rng.uniform(0.05, 0.20) / 252, rng.uniform(0.18, 0.40) / np.sqrt(252)
    close = rng.uniform(50, 300) * np.exp(np.cumsum(rng.normal(mu - 0.5 * sigma**2, sigma, n)))
    open_ = close * np.exp(rng.normal(0, sigma / 3, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, sigma / 2, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, sigma / 2, n)))
    vol = rng.lognormal(16, 0.4, n).astype(np.int64)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low,
                         "Close": close, "Volume": vol}, index=idx)


def load_prices(ticker, start, end, offline=False):
    """Download daily OHLCV with yfinance; fall back to synthetic data on failure."""
    if not offline:
        try:
            import yfinance as yf
            df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
            if df is not None and not df.empty:
                df.index = pd.to_datetime(df.index).tz_localize(None)
                df.index.name = "Date"
                return df[["Open", "High", "Low", "Close", "Volume"]], "yfinance"
            print(f"[warn] yfinance returned no rows for {ticker}.")
        except Exception as exc:                     # network, rate-limit, import errors
            print(f"[warn] yfinance failed for {ticker}: {exc}")
    print(f"[info] Using SYNTHETIC data for {ticker} (practice mode).")
    return synthetic_ohlcv(ticker, start, end), "synthetic"


# ----------------------------------------------------------------------------
# Lesson sections
# ----------------------------------------------------------------------------
def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def show_company_info(ticker, offline):
    section("1. Company metadata with yf.Ticker(...).info")
    if offline:
        print("(offline mode - metadata needs internet; skipping)")
        return
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        info = t.info or {}
        keys = ["longName", "symbol", "exchange", "currency", "sector", "industry",
                "country", "fullTimeEmployees", "marketCap", "trailingPE",
                "forwardPE", "dividendYield", "beta", "fiftyTwoWeekHigh", "fiftyTwoWeekLow"]
        for k in keys:
            print(f"  {k:<20}: {info.get(k, 'n/a')}")
        print(f"\n  info has {len(info)} fields in total. Try: print(yf.Ticker('{ticker}').info.keys())")

        section("2. Fast, lightweight quote data with fast_info")
        fi = t.fast_info
        for k in ["last_price", "previous_close", "open", "day_high", "day_low",
                  "market_cap", "shares", "year_high", "year_low"]:
            try:
                print(f"  {k:<16}: {fi[k]}")
            except Exception:
                print(f"  {k:<16}: n/a")
    except Exception as exc:
        print(f"[warn] Could not fetch info: {exc}")


def show_periods_and_intervals(ticker, offline):
    section("3. period / interval combinations (intraday data has limited history)")
    if offline:
        print("(offline mode - skipping live period/interval demo)")
        return
    import yfinance as yf
    t = yf.Ticker(ticker)
    for period, interval in [("5d", "1h"), ("1mo", "1d"), ("1y", "1wk"), ("5y", "1mo")]:
        try:
            df = t.history(period=period, interval=interval)
            print(f"  period={period:<4} interval={interval:<4} -> {len(df):>4} rows, "
                  f"first={df.index.min()}, last={df.index.max()}")
        except Exception as exc:
            print(f"  period={period} interval={interval} failed: {exc}")
    print("  Rule of thumb: 1m data ~7 days, <1d intervals ~60 days, 1h ~730 days.")


def inspect_and_clean(df):
    section("4. Inspecting the OHLCV DataFrame")
    print(df.head(), "\n...\n", df.tail(3))
    print("\nShape:", df.shape, "| Index type:", type(df.index).__name__)
    print("\nSummary statistics:\n", df.describe().round(2))

    section("5. Data quality checks")
    print("Missing values per column:\n", df.isna().sum())
    print("Duplicate dates:", df.index.duplicated().sum())
    bad = (df["High"] < df[["Open", "Close"]].max(axis=1)) | (df["Low"] > df[["Open", "Close"]].min(axis=1))
    print("Rows where High/Low are inconsistent:", int(bad.sum()))
    print("Zero-volume days:", int((df["Volume"] == 0).sum()))
    clean = df[~df.index.duplicated()].dropna().sort_index()
    return clean


def resample_demo(df):
    section("6. Resampling daily bars to weekly and monthly bars")
    rules = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    weekly = df.resample("W-FRI").agg(rules).dropna()
    monthly = df.resample("ME").agg(rules).dropna()
    print("Weekly bars (last 3):\n", weekly.tail(3).round(2))
    print("\nMonthly bars (last 3):\n", monthly.tail(3).round(2))
    return weekly, monthly


def plot_price(df, ticker, source):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(df.index, df["Close"], lw=1.2)
    ax1.set_title(f"{ticker} closing price ({source} data)")
    ax1.set_ylabel("Price")
    ax1.grid(alpha=0.3)
    ax2.bar(df.index, df["Volume"], width=1.0, color="grey")
    ax2.set_ylabel("Volume")
    fig.tight_layout()
    path = os.path.join(OUT_DIR, f"{ticker}_price_volume.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser(description="Week 1: yfinance basics")
    p.add_argument("--ticker", default="AAPL")
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", default=date.today().isoformat())
    p.add_argument("--offline", action="store_true", help="use synthetic data, no internet")
    args, _ = p.parse_known_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    ticker = args.ticker.upper()

    show_company_info(ticker, args.offline)
    show_periods_and_intervals(ticker, args.offline)

    df, source = load_prices(ticker, args.start, args.end, args.offline)
    df = inspect_and_clean(df)
    weekly, monthly = resample_demo(df)

    section("7. Saving data and charts")
    csv_path = os.path.join(OUT_DIR, f"{ticker}_daily.csv")
    df.to_csv(csv_path)
    monthly.to_csv(os.path.join(OUT_DIR, f"{ticker}_monthly.csv"))
    print("Saved:", csv_path)
    print("Saved:", plot_price(df, ticker, source))
    print("\nReload later with: pd.read_csv(path, index_col='Date', parse_dates=True)")


if __name__ == "__main__":
    main()

