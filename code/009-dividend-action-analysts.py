#!/usr/bin/env python3
"""
WEEK 9 - Dividends, Splits, Total Return and Analyst Data
=========================================================
Learning goals
  * Retrieve dividends, splits and all corporate actions with yfinance.
  * Understand adjusted vs unadjusted prices (auto_adjust) and why it matters.
  * Compute dividend yield, dividend growth (CAGR), payout ratio, streaks.
  * Compare price return vs total return (dividends reinvested).
  * Read analyst recommendations, price targets and earnings dates.

Run
  python code/009_dividend-actions-analysts.py --ticker KO
  python code/009_dividend-actions-analysts.py --ticker AAPL --offline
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
OUT_DIR = os.path.join(ROOT, "outputs", "week09")


def synthetic_history(ticker, start, end):
    """Unadjusted Close + Dividends column, plus derived 'Adj Close' (yfinance-like)."""
    idx = pd.bdate_range(start, end, name="Date")
    r = np.random.default_rng(zlib.crc32(ticker.encode()))
    n = len(idx)
    close = r.uniform(40, 150) * np.exp(np.cumsum(r.normal(0.0003, 0.012, n)))
    div = pd.Series(0.0, index=idx)
    q = r.uniform(0.003, 0.008) * close[0]
    for i, d in enumerate(idx):
        if d.month in (3, 6, 9, 12) and 14 <= d.day <= 16 and div[d.to_period("M").start_time:d].sum() == 0:
            div.iloc[i] = q
            if d.month == 3:
                q *= 1 + r.uniform(0.02, 0.08)         # annual raise
    df = pd.DataFrame({"Close": close, "Dividends": div.values, "Stock Splits": 0.0}, index=idx)
    # Back-adjust for dividends: multiply earlier prices by (1 - D/P_prev)
    factor = pd.Series(1.0, index=idx)
    for d in idx[df["Dividends"] > 0]:
        i = idx.get_loc(d)
        factor.iloc[:i] *= 1 - df["Dividends"].iloc[i] / df["Close"].iloc[i - 1]
    df["Adj Close"] = df["Close"] * factor
    return df


def load_history(ticker, start, end, offline=False):
    if not offline:
        try:
            import yfinance as yf
            df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False, actions=True)
            if df is not None and not df.empty:
                df.index = pd.to_datetime(df.index).tz_localize(None)
                if "Adj Close" not in df.columns:
                    adj = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
                    adj.index = pd.to_datetime(adj.index).tz_localize(None)
                    df["Adj Close"] = adj["Close"].reindex(df.index).ffill()
                return df, "yfinance"
            print(f"[warn] yfinance returned no rows for {ticker}.")
        except Exception as exc:
            print(f"[warn] yfinance failed for {ticker}: {exc}")
    print(f"[info] Using SYNTHETIC data for {ticker} (practice mode).")
    return synthetic_history(ticker, start, end), "synthetic"


def analyst_section(ticker, offline):
    print("\n" + "=" * 78 + "\n5. Analyst views and calendar\n" + "=" * 78)
    if offline:
        print("(offline mode - analyst data needs internet; skipping)")
        return
    import yfinance as yf
    t = yf.Ticker(ticker)
    for label, fn in [("Recommendations summary", lambda: t.recommendations),
                      ("Analyst price targets", lambda: t.analyst_price_targets),
                      ("Upgrades / downgrades (latest 8)",
                       lambda: t.upgrades_downgrades.head(8) if t.upgrades_downgrades is not None else None),
                      ("Earnings dates", lambda: t.earnings_dates.head(8) if t.earnings_dates is not None else None),
                      ("Calendar", lambda: t.calendar)]:
        try:
            val = fn()
            print(f"\n{label}:\n{val if val is not None and len(val) else 'n/a'}")
        except Exception as exc:
            print(f"\n{label}: unavailable ({exc})")
    print("\nAnalyst targets are opinions with a documented optimism bias - treat as sentiment.")


def main():
    p = argparse.ArgumentParser(description="Week 9: dividends and corporate actions")
    p.add_argument("--ticker", default="KO")
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default=date.today().isoformat())
    p.add_argument("--offline", action="store_true")
    args, _ = p.parse_known_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    tk = args.ticker.upper()

    df, src = load_history(tk, args.start, args.end, args.offline)
    divs = df.loc[df["Dividends"] > 0, "Dividends"]
    splits = df.loc[df.get("Stock Splits", pd.Series(0, index=df.index)) > 0, "Stock Splits"]

    print("=" * 78 + f"\n1. Corporate actions for {tk} ({src})\n" + "=" * 78)
    print(f"Dividend payments: {len(divs)} | Last 8:\n{divs.tail(8).round(4).to_string()}")
    print(f"\nStock splits: {splits.to_dict() if len(splits) else 'none in this period'}")
    print("Tip: yf.Ticker(t).dividends / .splits / .actions return the same data directly.")

    print("\n" + "=" * 78 + "\n2. Dividend metrics\n" + "=" * 78)
    if len(divs) == 0:
        print("This stock paid no dividends in the period.")
    else:
        annual = divs.groupby(divs.index.year).sum()
        this_year = date.today().year
        full = annual[annual.index < this_year]           # drop the partial current year
        print("Dividends per share by year:\n", annual.round(3).to_string())
        ttm = divs[divs.index > df.index[-1] - pd.Timedelta(days=365)].sum()
        price = df["Close"].iloc[-1]
        print(f"\nTrailing-12-month dividend: ${ttm:.3f} | price ${price:.2f} "
              f"| TTM yield {ttm / price:.2%}")
        if len(full) >= 6:
            c5 = (full.iloc[-1] / full.iloc[-6]) ** (1 / 5) - 1
            print(f"5-year dividend CAGR: {c5:.2%}")
        raises = (full.diff() > 0).astype(int)
        streak = 0
        for v in raises[::-1]:
            if v:
                streak += 1
            else:
                break
        print(f"Consecutive annual increases (in data): {streak}")
        if not args.offline:
            try:
                import yfinance as yf
                info = yf.Ticker(tk).info
                print(f"Payout ratio (info): {info.get('payoutRatio')}, "
                      f"EPS: {info.get('trailingEps')}, "
                      f"5y avg yield: {info.get('fiveYearAvgDividendYield')}")
            except Exception:
                pass

    print("\n" + "=" * 78 + "\n3. Adjusted vs unadjusted prices\n" + "=" * 78)
    first = df.iloc[0]
    print(f"First day: Close {first['Close']:.2f} vs Adj Close {first['Adj Close']:.2f}")
    print("Adj Close lowers past prices by dividends (and splits) so % changes = total return.")

    print("\n" + "=" * 78 + "\n4. Price return vs total return\n" + "=" * 78)
    years = (df.index[-1] - df.index[0]).days / 365.25
    pr = df["Close"].iloc[-1] / df["Close"].iloc[0] - 1
    tr = df["Adj Close"].iloc[-1] / df["Adj Close"].iloc[0] - 1
    # Manual DRIP simulation: reinvest each dividend at that day's close
    shares, s_hist = 1.0, []
    for d, row in df.iterrows():
        if row["Dividends"] > 0:
            shares += shares * row["Dividends"] / row["Close"]
        s_hist.append(shares * row["Close"])
    drip = pd.Series(s_hist, index=df.index) / df["Close"].iloc[0]
    print(f"Price-only return : {pr:8.1%}  (CAGR {(1 + pr) ** (1 / years) - 1:.2%})")
    print(f"Total return (Adj): {tr:8.1%}  (CAGR {(1 + tr) ** (1 / years) - 1:.2%})")
    print(f"Manual DRIP sim   : {drip.iloc[-1] - 1:8.1%}  (should be close to Adj Close result)")
    print(f"Shares owned after reinvesting from 1 share: {shares:.3f}")
    print("Note: if a split occurred, the unadjusted Close jumps; Adj Close is split-adjusted.")

    analyst_section(tk, args.offline)

    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    ax[0].plot(df.index, df["Close"] / df["Close"].iloc[0], label="Price return")
    ax[0].plot(df.index, df["Adj Close"] / df["Adj Close"].iloc[0], label="Total return (Adj Close)")
    ax[0].set_title(f"{tk}: growth of $1 ({src})")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    if len(divs):
        annual = divs.groupby(divs.index.year).sum()
        ax[1].bar(annual.index.astype(str), annual.values)
        ax[1].set_title("Dividends per share by calendar year")
        ax[1].tick_params(axis="x", rotation=60)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, f"{tk}_dividends_total_return.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    divs.to_csv(os.path.join(OUT_DIR, f"{tk}_dividends.csv"))
    print("\nSaved:", path)


if __name__ == "__main__":
    main()

