#!/usr/bin/env python3
"""
WEEK 5 - Measuring Risk
=======================
Learning goals
  * Volatility (static and rolling) and volatility regimes.
  * Drawdowns: maximum drawdown, drawdown duration, recovery.
  * Value at Risk (historical, parametric, Monte Carlo) and Expected Shortfall (CVaR).
  * Risk-adjusted performance: Sharpe, Sortino, Calmar ratios.

Run
  python code/005-risk-metrics.py --ticker TSLA --rf 0.04
  python code/005-risk-metrics.py --offline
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
OUT_DIR = os.path.join(ROOT, "outputs", "week05")
TD = 252
Z = {0.95: 1.6449, 0.99: 2.3263}          # standard-normal quantiles


def synthetic_ohlcv(ticker, start, end):
    idx = pd.bdate_range(start, end, name="Date")
    rng = np.random.default_rng(zlib.crc32(ticker.encode()))
    n = len(idx)
    mu, sigma = rng.uniform(0.05, 0.20) / 252, rng.uniform(0.18, 0.40) / np.sqrt(252)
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


def drawdown_table(price):
    peak = price.cummax()
    dd = price / peak - 1
    mdd = dd.min()
    trough = dd.idxmin()
    peak_date = price.loc[:trough].idxmax()
    after = price.loc[trough:]
    rec = after[after >= price.loc[peak_date]]
    recovery = rec.index[0] if len(rec) else None
    return dd, mdd, peak_date, trough, recovery


def top_drawdowns(dd, k=5):
    """Find the k deepest separate drawdown episodes."""
    episodes, in_dd, start = [], False, None
    for d, v in dd.items():
        if v < 0 and not in_dd:
            in_dd, start = True, d
        elif v == 0 and in_dd:
            seg = dd.loc[start:d]
            episodes.append((start, seg.idxmin(), d, seg.min()))
            in_dd = False
    if in_dd:
        seg = dd.loc[start:]
        episodes.append((start, seg.idxmin(), None, seg.min()))
    ep = pd.DataFrame(episodes, columns=["start", "trough", "recovered", "depth"])
    return ep.nsmallest(k, "depth")


def main():
    p = argparse.ArgumentParser(description="Week 5: risk metrics")
    p.add_argument("--ticker", default="TSLA")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default=date.today().isoformat())
    p.add_argument("--rf", type=float, default=0.04, help="annual risk-free rate")
    p.add_argument("--position", type=float, default=100_000, help="$ position for VaR")
    p.add_argument("--offline", action="store_true")
    args, _ = p.parse_known_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    ticker = args.ticker.upper()

    df, source = load_prices(ticker, args.start, args.end, args.offline)
    price = df["Close"]
    r = price.pct_change().dropna()
    rf_d = (1 + args.rf) ** (1 / TD) - 1

    print(f"\n{ticker} risk report ({source}) {r.index[0].date()} -> {r.index[-1].date()}")
    print("-" * 70)

    # Volatility
    vol = r.std() * np.sqrt(TD)
    roll_vol = r.rolling(21).std() * np.sqrt(TD)
    ewma_vol = np.sqrt((r**2).ewm(alpha=0.06, adjust=False).mean() * TD)   # RiskMetrics lambda=0.94
    print(f"Annualized volatility        : {vol:.2%}")
    print(f"Current 21d realized vol     : {roll_vol.iloc[-1]:.2%}")
    print(f"Current EWMA vol (lambda .94): {ewma_vol.iloc[-1]:.2%}")
    print(f"Downside deviation (ann.)    : {np.sqrt((np.minimum(r - rf_d, 0) ** 2).mean() * TD):.2%}")

    # Drawdowns
    dd, mdd, pk, tr, rec = drawdown_table(price)
    print(f"\nMaximum drawdown             : {mdd:.2%}")
    print(f"  peak {pk.date()} -> trough {tr.date()} -> "
          f"{'recovered ' + str(rec.date()) if rec is not None else 'NOT yet recovered'}")
    print(f"Current drawdown             : {dd.iloc[-1]:.2%}")
    print("\nFive deepest drawdown episodes:")
    print(top_drawdowns(dd).to_string(index=False,
          formatters={"depth": "{:.1%}".format}))

    # VaR / CVaR (1-day)
    print(f"\n1-day Value at Risk on a ${args.position:,.0f} position")
    mu, sd = r.mean(), r.std()
    rng = np.random.default_rng(0)
    sims = rng.normal(mu, sd, 100_000)
    for cl in (0.95, 0.99):
        q = 1 - cl
        hist_var = -np.quantile(r, q)
        para_var = -(mu - Z[cl] * sd)
        mc_var = -np.quantile(sims, q)
        cvar = -r[r <= -hist_var].mean()
        print(f"  {int(cl*100)}%  historical {hist_var:6.2%} (${hist_var*args.position:,.0f})"
              f" | parametric {para_var:6.2%} | MonteCarlo {mc_var:6.2%}"
              f" | CVaR/ES {cvar:6.2%} (${cvar*args.position:,.0f})")
    breaches = (r < -(-np.quantile(r, 0.05))).mean()
    print(f"  Backtest: 95% VaR breached on {breaches:.2%} of days (expected 5%)")
    print(f"  10-day VaR(99%) by sqrt-time rule: {-np.quantile(r, 0.01) * np.sqrt(10):.2%}")

    # Ratios
    years = len(r) / TD
    cagr = (1 + r).prod() ** (1 / years) - 1
    excess = r - rf_d
    sharpe = excess.mean() / r.std() * np.sqrt(TD)
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean())
    sortino = excess.mean() / downside * np.sqrt(TD)
    calmar = cagr / abs(mdd)
    print(f"\nCAGR {cagr:.2%} | Sharpe {sharpe:.2f} | Sortino {sortino:.2f} | Calmar {calmar:.2f}")

    roll_sharpe = (excess.rolling(TD).mean() / r.rolling(TD).std()) * np.sqrt(TD)

    fig, ax = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    ax[0].plot(price.index, price, lw=1)
    ax[0].set_title(f"{ticker} price ({source})")
    ax[1].fill_between(dd.index, dd * 100, 0, color="red", alpha=0.4)
    ax[1].set_title(f"Underwater chart - drawdown % (max {mdd:.1%})")
    ax[2].plot(roll_vol.index, roll_vol * 100, lw=0.9, label="21d realized")
    ax[2].plot(ewma_vol.index, ewma_vol * 100, lw=0.9, label="EWMA")
    ax[2].set_title("Annualized volatility %")
    ax[2].legend()
    ax[3].plot(roll_sharpe.index, roll_sharpe, lw=1)
    ax[3].axhline(0, color="k", lw=0.7)
    ax[3].set_title("Rolling 1-year Sharpe ratio")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, f"{ticker}_risk_dashboard.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)

    fig, axh = plt.subplots(figsize=(10, 5))
    axh.hist(r * 100, bins=120, alpha=0.7)
    for cl, c in ((0.95, "orange"), (0.99, "red")):
        axh.axvline(np.quantile(r, 1 - cl) * 100, color=c, ls="--", label=f"VaR {int(cl*100)}%")
    axh.set_title("Daily return distribution with historical VaR cut-offs (%)")
    axh.legend()
    fig.tight_layout()
    path2 = os.path.join(OUT_DIR, f"{ticker}_var_histogram.png")
    fig.savefig(path2, dpi=120)
    plt.close(fig)
    print("\nSaved:", path, "\nSaved:", path2)


if __name__ == "__main__":
    main()

