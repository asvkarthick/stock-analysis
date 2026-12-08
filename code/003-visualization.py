#!/usr/bin/env python3
"""
WEEK 3 - Visualizing Price Action: Candlesticks, Volume, Comparisons
====================================================================
Learning goals
  * Draw candlestick charts from scratch with matplotlib (no extra packages).
  * Add moving-average overlays and a volume panel.
  * Compare several stocks on one chart by normalizing to 100.
  * Visualize relative strength (stock / benchmark) and a correlation heatmap.

Run
  python code/003-visualization.py --ticker NVDA --peers AAPL MSFT GOOGL --benchmark SPY
  python code/003-visualization.py --offline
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
import matplotlib.dates as mdates

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(os.getcwd())))
BENCHMARKS = {"SPY", "^GSPC", "QQQ", "^IXIC", "VOO", "IVV", "DIA", "^DJI", "VTI"}
OUT_DIR = os.path.join(ROOT, "outputs", "week03")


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


def synthetic_close_panel(tickers, start, end):
    """Correlated fake closes: each stock = beta * market + own noise."""
    idx = pd.bdate_range(start, end, name="Date")
    rng = np.random.default_rng(42)
    mkt = rng.normal(0.0004, 0.011, len(idx))
    out = {}
    for t in tickers:
        r = np.random.default_rng(zlib.crc32(t.encode()))
        if t in BENCHMARKS:                       # an index fund ~ the market itself
            ret = mkt + r.normal(0, 0.001, len(idx))
        else:
            beta = r.uniform(0.6, 1.6)
            ret = beta * mkt + r.normal(r.uniform(0, 0.0004), r.uniform(0.006, 0.014), len(idx))
        out[t] = r.uniform(50, 300) * np.exp(np.cumsum(ret))
    return pd.DataFrame(out, index=idx)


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


def load_close_panel(tickers, start, end, offline=False):
    """Adjusted closes for many tickers in one call via yf.download."""
    if not offline:
        try:
            import yfinance as yf
            data = yf.download(tickers, start=start, end=end, auto_adjust=True,
                               progress=False, group_by="column")
            close = data["Close"]
            if isinstance(close, pd.Series):
                close = close.to_frame(tickers[0])
            close.index = pd.to_datetime(close.index)
            if close.index.tz is not None:
                close.index = close.index.tz_localize(None)
            close = close.dropna(how="all")
            missing = [t for t in tickers if t not in close.columns or close[t].isna().all()]
            if not close.empty and not missing:
                return close[tickers], "yfinance"
            print(f"[warn] Missing data for: {missing}")
        except Exception as exc:
            print(f"[warn] yf.download failed: {exc}")
    print("[info] Using SYNTHETIC correlated data (practice mode).")
    return synthetic_close_panel(tickers, start, end), "synthetic"


def candlestick(ax, df, width=0.6):
    """Draw candles: body = open->close, wick = low->high; green up, red down."""
    x = mdates.date2num(df.index.to_pydatetime())
    up = df["Close"] >= df["Open"]
    colors = np.where(up, "#26a69a", "#ef5350")
    ax.vlines(x, df["Low"], df["High"], colors=colors, lw=0.8)
    body_bottom = np.minimum(df["Open"], df["Close"])
    body_height = (df["Close"] - df["Open"]).abs().clip(lower=1e-9)
    ax.bar(x, body_height, width, bottom=body_bottom, color=colors, edgecolor=colors)
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))


def main():
    p = argparse.ArgumentParser(description="Week 3: visualization")
    p.add_argument("--ticker", default="NVDA")
    p.add_argument("--peers", nargs="+", default=["AAPL", "MSFT", "GOOGL", "AMZN"])
    p.add_argument("--benchmark", default="SPY")
    p.add_argument("--start", default="2021-01-01")
    p.add_argument("--end", default=date.today().isoformat())
    p.add_argument("--days", type=int, default=120, help="candles to show")
    p.add_argument("--offline", action="store_true")
    args, _ = p.parse_known_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    ticker, bench = args.ticker.upper(), args.benchmark.upper()

    df, source = load_prices(ticker, args.start, args.end, args.offline)
    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    recent = df.tail(args.days)

    # ---- Chart 1: candlestick + MAs + volume ---------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    candlestick(ax1, recent)
    ax1.plot(recent.index, recent["SMA20"], label="SMA 20", lw=1.2)
    ax1.plot(recent.index, recent["SMA50"], label="SMA 50", lw=1.2)
    ax1.set_title(f"{ticker} - last {args.days} sessions ({source})")
    ax1.legend()
    ax1.grid(alpha=0.3)
    vcol = np.where(recent["Close"] >= recent["Open"], "#26a69a", "#ef5350")
    ax2.bar(mdates.date2num(recent.index.to_pydatetime()), recent["Volume"], 0.6, color=vcol)
    ax2.plot(recent.index, recent["Volume"].rolling(20).mean(), "k-", lw=1, label="20d avg vol")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    p1 = os.path.join(OUT_DIR, f"{ticker}_candlestick.png")
    fig.savefig(p1, dpi=120)
    plt.close(fig)
    print("Saved:", p1)

    # ---- Chart 2: normalized comparison ---------------------------------------
    tickers = list(dict.fromkeys([ticker] + [t.upper() for t in args.peers] + [bench]))
    panel, psrc = load_close_panel(tickers, args.start, args.end, args.offline)
    panel = panel.ffill().dropna()
    norm = panel / panel.iloc[0] * 100                 # rebase every series to 100
    fig, ax = plt.subplots(figsize=(12, 6))
    for col in norm.columns:
        ax.plot(norm.index, norm[col], lw=2.2 if col == ticker else 1.1,
                ls="--" if col == bench else "-", label=col)
    ax.set_title(f"Performance rebased to 100 ({psrc})")
    ax.set_yscale("log")                               # log scale: equal % moves look equal
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    p2 = os.path.join(OUT_DIR, "normalized_comparison.png")
    fig.savefig(p2, dpi=120)
    plt.close(fig)
    print("Saved:", p2)

    print("\nTotal return over the period:")
    print((norm.iloc[-1] / 100 - 1).sort_values(ascending=False).map("{:.1%}".format).to_string())

    # ---- Chart 3: relative strength + correlation heatmap ---------------------
    rs = panel[ticker] / panel[bench]
    rs = rs / rs.iloc[0]
    corr = panel.pct_change().dropna().corr()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5))
    a1.plot(rs.index, rs, lw=1.3)
    a1.plot(rs.index, rs.rolling(50).mean(), lw=1, label="50d avg")
    a1.axhline(1, color="k", lw=0.7)
    a1.set_title(f"Relative strength {ticker}/{bench} (rising = outperforming)")
    a1.legend()
    a1.grid(alpha=0.3)
    im = a2.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    a2.set_xticks(range(len(corr)), corr.columns, rotation=45)
    a2.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            a2.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    a2.set_title("Correlation of daily returns")
    fig.colorbar(im, ax=a2)
    fig.tight_layout()
    p3 = os.path.join(OUT_DIR, "relative_strength_correlation.png")
    fig.savefig(p3, dpi=120)
    plt.close(fig)
    print("Saved:", p3)


if __name__ == "__main__":
    main()

