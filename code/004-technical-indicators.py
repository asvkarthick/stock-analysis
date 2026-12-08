#!/usr/bin/env python3
"""
WEEK 4 - Technical Indicators from Scratch
==========================================
Learning goals
  * Implement trend indicators: SMA, EMA, MACD.
  * Implement momentum/oscillators: RSI (Wilder), Stochastic %K/%D.
  * Implement volatility indicators: Bollinger Bands, ATR.
  * Implement a volume indicator: On-Balance Volume (OBV).
  * Turn indicators into readable signals and a multi-panel chart.

Run
  python code/004-technical-indicators.py --ticker MSFT
  python code/004-technical-indicators.py --offline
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
OUT_DIR = os.path.join(ROOT, "outputs", "week04")


def synthetic_ohlcv(ticker, start, end):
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


# ----------------------------------------------------------------------------
# Indicator library
# ----------------------------------------------------------------------------
def sma(s, n):
    return s.rolling(n).mean()


def ema(s, n):
    # alpha = 2/(n+1); adjust=False gives the classic recursive EMA
    return s.ewm(span=n, adjust=False).mean()


def macd(close, fast=12, slow=26, signal=9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def rsi(close, n=14):
    """Wilder's RSI: smoothed average gain / average loss, scaled to 0..100."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100)


def bollinger(close, n=20, k=2.0):
    mid = sma(close, n)
    sd = close.rolling(n).std()
    upper, lower = mid + k * sd, mid - k * sd
    pct_b = (close - lower) / (upper - lower)
    bandwidth = (upper - lower) / mid
    return mid, upper, lower, pct_b, bandwidth


def atr(df, n=14):
    prev = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"],
                    (df["High"] - prev).abs(),
                    (df["Low"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def stochastic(df, n=14, d=3):
    lo, hi = df["Low"].rolling(n).min(), df["High"].rolling(n).max()
    k = 100 * (df["Close"] - lo) / (hi - lo)
    return k, k.rolling(d).mean()


def obv(df):
    direction = np.sign(df["Close"].diff()).fillna(0)
    return (direction * df["Volume"]).cumsum()


def add_indicators(df):
    out = df.copy()
    c = out["Close"]
    out["SMA50"], out["SMA200"] = sma(c, 50), sma(c, 200)
    out["EMA20"] = ema(c, 20)
    out["MACD"], out["MACD_signal"], out["MACD_hist"] = macd(c)
    out["RSI14"] = rsi(c)
    out["BB_mid"], out["BB_up"], out["BB_low"], out["BB_pctB"], out["BB_width"] = bollinger(c)
    out["ATR14"] = atr(out)
    out["ATR_pct"] = out["ATR14"] / c
    out["STOCH_K"], out["STOCH_D"] = stochastic(out)
    out["OBV"] = obv(out)
    return out


def interpret(row):
    """Plain-English reading of the latest indicator values."""
    msgs = []
    msgs.append("Long-term trend UP (SMA50 > SMA200)" if row.SMA50 > row.SMA200
                else "Long-term trend DOWN (SMA50 < SMA200)")
    msgs.append("Price above 200-day SMA" if row.Close > row.SMA200 else "Price below 200-day SMA")
    msgs.append("MACD bullish (line > signal)" if row.MACD > row.MACD_signal
                else "MACD bearish (line < signal)")
    if row.RSI14 > 70:
        msgs.append(f"RSI {row.RSI14:.0f}: overbought zone")
    elif row.RSI14 < 30:
        msgs.append(f"RSI {row.RSI14:.0f}: oversold zone")
    else:
        msgs.append(f"RSI {row.RSI14:.0f}: neutral")
    if row.BB_pctB > 1:
        msgs.append("Close above upper Bollinger band")
    elif row.BB_pctB < 0:
        msgs.append("Close below lower Bollinger band")
    msgs.append(f"ATR = {row.ATR_pct:.2%} of price (typical daily range)")
    return msgs


def main():
    p = argparse.ArgumentParser(description="Week 4: technical indicators")
    p.add_argument("--ticker", default="MSFT")
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default=date.today().isoformat())
    p.add_argument("--days", type=int, default=300, help="sessions to plot")
    p.add_argument("--offline", action="store_true")
    args, _ = p.parse_known_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    ticker = args.ticker.upper()

    df, source = load_prices(ticker, args.start, args.end, args.offline)
    ind = add_indicators(df)

    cols = ["Close", "SMA50", "SMA200", "MACD", "MACD_signal", "RSI14",
            "BB_pctB", "ATR14", "STOCH_K", "STOCH_D"]
    print(f"\nLatest indicator values for {ticker} ({source}):")
    print(ind[cols].tail(5).round(2).to_string())
    print("\nInterpretation of the most recent bar:")
    for m in interpret(ind.iloc[-1]):
        print("  -", m)

    # Event detection: crossovers
    golden = (ind["SMA50"] > ind["SMA200"]) & (ind["SMA50"].shift() <= ind["SMA200"].shift())
    death = (ind["SMA50"] < ind["SMA200"]) & (ind["SMA50"].shift() >= ind["SMA200"].shift())
    macd_up = (ind["MACD"] > ind["MACD_signal"]) & (ind["MACD"].shift() <= ind["MACD_signal"].shift())
    print("\nRecent golden crosses:", [d.date().isoformat() for d in ind.index[golden]][-3:])
    print("Recent death crosses :", [d.date().isoformat() for d in ind.index[death]][-3:])
    print("Recent MACD bullish crosses:", [d.date().isoformat() for d in ind.index[macd_up]][-5:])

    csv = os.path.join(OUT_DIR, f"{ticker}_indicators.csv")
    ind.round(4).to_csv(csv)
    print("\nSaved:", csv)

    v = ind.tail(args.days)
    fig, ax = plt.subplots(4, 1, figsize=(13, 12), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1.2, 1.2, 1.2]})
    ax[0].plot(v.index, v["Close"], "k", lw=1.2, label="Close")
    ax[0].plot(v.index, v["SMA50"], lw=1, label="SMA50")
    ax[0].plot(v.index, v["SMA200"], lw=1, label="SMA200")
    ax[0].fill_between(v.index, v["BB_low"], v["BB_up"], alpha=0.12, label="Bollinger 20,2")
    ax[0].set_title(f"{ticker} technical dashboard ({source})")
    ax[0].legend(loc="upper left", fontsize=8)
    ax[1].plot(v.index, v["MACD"], lw=1, label="MACD")
    ax[1].plot(v.index, v["MACD_signal"], lw=1, label="Signal")
    ax[1].bar(v.index, v["MACD_hist"], color=np.where(v["MACD_hist"] >= 0, "g", "r"), alpha=0.5)
    ax[1].legend(loc="upper left", fontsize=8)
    ax[2].plot(v.index, v["RSI14"], color="purple", lw=1)
    ax[2].axhline(70, color="r", ls="--", lw=0.8)
    ax[2].axhline(30, color="g", ls="--", lw=0.8)
    ax[2].set_ylabel("RSI 14")
    ax[2].set_ylim(0, 100)
    ax[3].plot(v.index, v["OBV"], color="teal", lw=1)
    ax[3].set_ylabel("OBV")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, f"{ticker}_technical_dashboard.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("Saved:", path)


if __name__ == "__main__":
    main()

