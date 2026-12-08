#!/usr/bin/env python3
"""
WEEK 6 - Benchmarks, Correlation, Beta and Alpha (CAPM)
=======================================================
Learning goals
  * Download a group of stocks and a market benchmark together with yf.download.
  * Compute correlation and covariance matrices.
  * Estimate beta, alpha and R-squared with an OLS regression (CAPM / market model).
  * Measure rolling beta, tracking error, information ratio and up/down capture.

Run
  python code/006-benchmark-beta.py --tickers AAPL MSFT NVDA JPM XOM KO --benchmark SPY
  python code/006-benchmark-beta.py --offline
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
BENCHMARKS = {"SPY", "^GSPC", "QQQ", "^IXIC", "VOO", "IVV", "DIA", "^DJI", "VTI"}
OUT_DIR = os.path.join(ROOT, "outputs", "week06")
TD = 252


def synthetic_close_panel(tickers, start, end):
    idx = pd.bdate_range(start, end, name="Date")
    rng = np.random.default_rng(42)
    mkt = rng.normal(0.0004, 0.011, len(idx))
    out = {}
    for t in tickers:
        r = np.random.default_rng(zlib.crc32(t.encode()))
        if t in BENCHMARKS:                       # an index fund ~ the market itself
            ret = mkt + r.normal(0, 0.001, len(idx))
        else:
            beta = r.uniform(0.5, 1.7)
            ret = beta * mkt + r.normal(r.uniform(-0.0001, 0.0004), r.uniform(0.006, 0.014), len(idx))
        out[t] = r.uniform(50, 300) * np.exp(np.cumsum(ret))
    return pd.DataFrame(out, index=idx)


def load_close_panel(tickers, start, end, offline=False):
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


def capm_regression(stock_ex, mkt_ex):
    """OLS of stock excess returns on market excess returns: r_s = a + b r_m + e."""
    x, y = mkt_ex.values, stock_ex.values
    beta, alpha = np.polyfit(x, y, 1)
    resid = y - (alpha + beta * x)
    r2 = 1 - resid.var() / y.var()
    n = len(x)
    se_beta = np.sqrt(resid.var(ddof=2) / ((x - x.mean()) ** 2).sum())
    se_alpha = np.sqrt(resid.var(ddof=2) * (1 / n + x.mean() ** 2 / ((x - x.mean()) ** 2).sum()))
    return alpha, beta, r2, alpha / se_alpha, beta / se_beta, resid


def capture_ratios(s, m):
    up, down = m > 0, m < 0
    upc = (1 + s[up]).prod() ** (1 / up.sum()) - 1
    upm = (1 + m[up]).prod() ** (1 / up.sum()) - 1
    dnc = (1 + s[down]).prod() ** (1 / down.sum()) - 1
    dnm = (1 + m[down]).prod() ** (1 / down.sum()) - 1
    return upc / upm, dnc / dnm


def main():
    p = argparse.ArgumentParser(description="Week 6: beta and benchmark analysis")
    p.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT", "NVDA", "JPM", "XOM", "KO"])
    p.add_argument("--benchmark", default="SPY")
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", default=date.today().isoformat())
    p.add_argument("--rf", type=float, default=0.04)
    p.add_argument("--offline", action="store_true")
    args, _ = p.parse_known_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    tickers = [t.upper() for t in args.tickers]
    bench = args.benchmark.upper()

    prices, source = load_close_panel(tickers + [bench], args.start, args.end, args.offline)
    rets = prices.ffill().pct_change().dropna()
    rf_d = (1 + args.rf) ** (1 / TD) - 1
    ex = rets - rf_d
    m = rets[bench]

    print(f"\nData source: {source} | {rets.index[0].date()} -> {rets.index[-1].date()} "
          f"| {len(rets)} daily observations")
    print("\nCorrelation matrix of daily returns:")
    print(rets.corr().round(2).to_string())
    print("\nAnnualized covariance matrix:")
    print((rets.cov() * TD).round(4).to_string())

    rows = []
    for t in tickers:
        a, b, r2, ta, tb, resid = capm_regression(ex[t], ex[bench])
        te = (rets[t] - m).std() * np.sqrt(TD)
        ir = (rets[t] - m).mean() * TD / te
        upc, dnc = capture_ratios(rets[t], m)
        beta_cov = rets[t].cov(m) / m.var()       # same beta via cov/var
        rows.append({"Ticker": t, "Beta": b, "Beta(cov/var)": beta_cov,
                     "Alpha(ann.)": a * TD, "t(alpha)": ta, "R2": r2,
                     "Corr": rets[t].corr(m), "Vol": rets[t].std() * np.sqrt(TD),
                     "Idio vol": resid.std() * np.sqrt(TD), "TrackErr": te,
                     "InfoRatio": ir, "UpCapture": upc, "DownCapture": dnc})
    res = pd.DataFrame(rows).set_index("Ticker").sort_values("Beta", ascending=False)
    print(f"\nCAPM / market-model statistics vs {bench}:")
    print(res.round(3).to_string())
    res.round(4).to_csv(os.path.join(OUT_DIR, "capm_stats.csv"))
    print("\nReading the table:")
    print("  Beta > 1 amplifies market moves; alpha is the return not explained by beta.")
    print("  |t(alpha)| < 2 means the alpha is NOT statistically different from zero.")
    print("  R2 = share of a stock's variance explained by the market.")

    # Charts
    n = len(tickers)
    cols = 3
    rws = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(14, 4 * rws), squeeze=False)
    for i, t in enumerate(tickers):
        ax = axes[i // cols][i % cols]
        ax.scatter(ex[bench] * 100, ex[t] * 100, s=3, alpha=0.3)
        xs = np.linspace(ex[bench].min(), ex[bench].max(), 50)
        ax.plot(xs * 100, (res.loc[t, "Alpha(ann.)"] / TD + res.loc[t, "Beta"] * xs) * 100, "r")
        ax.set_title(f"{t}: beta={res.loc[t, 'Beta']:.2f}  R2={res.loc[t, 'R2']:.2f}")
        ax.set_xlabel(f"{bench} excess return %")
        ax.grid(alpha=0.3)
    for j in range(n, rws * cols):
        axes[j // cols][j % cols].axis("off")
    fig.tight_layout()
    p1 = os.path.join(OUT_DIR, "capm_scatter.png")
    fig.savefig(p1, dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    for t in tickers:
        rb = rets[t].rolling(TD).cov(m) / m.rolling(TD).var()
        ax.plot(rb.index, rb, lw=1, label=t)
    ax.axhline(1, color="k", ls="--", lw=0.8)
    ax.set_title(f"Rolling 1-year beta vs {bench} ({source})")
    ax.legend(ncol=4)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p2 = os.path.join(OUT_DIR, "rolling_beta.png")
    fig.savefig(p2, dpi=110)
    plt.close(fig)

    # Security Market Line: expected return = rf + beta * (E[Rm] - rf)
    mkt_prem = m.mean() * TD - args.rf
    fig, ax = plt.subplots(figsize=(8, 6))
    bs = np.linspace(0, res["Beta"].max() * 1.2, 50)
    ax.plot(bs, (args.rf + bs * mkt_prem) * 100, "k--", label="Security Market Line")
    for t in tickers:
        ax.scatter(res.loc[t, "Beta"], rets[t].mean() * TD * 100)
        ax.annotate(t, (res.loc[t, "Beta"], rets[t].mean() * TD * 100))
    ax.set_xlabel("Beta")
    ax.set_ylabel("Annualized mean return %")
    ax.set_title("Stocks above the SML earned positive alpha")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p3 = os.path.join(OUT_DIR, "security_market_line.png")
    fig.savefig(p3, dpi=110)
    plt.close(fig)
    print("\nSaved:", p1, "\nSaved:", p2, "\nSaved:", p3)


if __name__ == "__main__":
    main()

