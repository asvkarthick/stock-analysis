#!/usr/bin/env python3
"""
WEEK 10 - Portfolio Analysis and Modern Portfolio Theory
========================================================
Learning goals
  * Combine stocks into a portfolio: weights, portfolio return and variance (w' S w).
  * See diversification at work: portfolio volatility < weighted average volatility.
  * Simulate thousands of random portfolios to trace the efficient frontier.
  * Find minimum-variance and maximum-Sharpe portfolios; compare with equal-weight
    and inverse-volatility weights.
  * Decompose risk into per-asset risk contributions.
  * Backtest buy-and-hold vs monthly rebalancing against a benchmark.

Run
  python code/010-portfolio-analysis.py --tickers AAPL MSFT JNJ JPM XOM PG --benchmark SPY
  python code/010-portfolio-analysis.py --offline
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
OUT_DIR = os.path.join(ROOT, "outputs", "week10")
TD = 252


def synthetic_close_panel(tickers, start, end):
    idx = pd.bdate_range(start, end, name="Date")
    rng = np.random.default_rng(42)
    mkt = rng.normal(0.0004, 0.011, len(idx))
    out = {}
    for t in tickers:
        r = np.random.default_rng(zlib.crc32(t.encode()))
        if t in BENCHMARKS:
            ret = mkt + r.normal(0, 0.001, len(idx))
        else:
            beta = r.uniform(0.4, 1.5)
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


def port_stats(w, mu, cov, rf):
    ret = float(w @ mu)
    vol = float(np.sqrt(w @ cov @ w))
    return ret, vol, (ret - rf) / vol


def risk_contributions(w, cov):
    port_vol = np.sqrt(w @ cov @ w)
    marginal = cov @ w / port_vol
    rc = w * marginal
    return rc / port_vol                      # fractions that sum to 1


def backtest(prices, w, rebalance=None):
    """Simulate a $1 portfolio. rebalance: None (buy & hold) or pandas offset like 'ME'."""
    rets = prices.pct_change().fillna(0)
    value, holdings = 1.0, w.copy()           # holdings = $ in each asset
    out = []
    rebal_dates = set(prices.resample(rebalance).last().index) if rebalance else set()
    for d, r in rets.iterrows():
        holdings = holdings * (1 + r.values)
        value = holdings.sum()
        out.append(value)
        if d in rebal_dates:
            holdings = value * w
    return pd.Series(out, index=prices.index)


def summarize(curve, rf):
    r = curve.pct_change().dropna()
    yrs = len(r) / TD
    cagr = curve.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(TD)
    mdd = (curve / curve.cummax() - 1).min()
    return {"CAGR": cagr, "Vol": vol, "Sharpe": (cagr - rf) / vol, "MaxDD": mdd,
            "Final $1": curve.iloc[-1]}


def main():
    p = argparse.ArgumentParser(description="Week 10: portfolio analysis")
    p.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT", "JNJ", "JPM", "XOM", "PG"])
    p.add_argument("--benchmark", default="SPY")
    p.add_argument("--start", default="2018-01-01")
    p.add_argument("--end", default=date.today().isoformat())
    p.add_argument("--rf", type=float, default=0.04)
    p.add_argument("--n", type=int, default=20000, help="random portfolios")
    p.add_argument("--max-weight", type=float, default=1.0, help="cap per asset, e.g. 0.35")
    p.add_argument("--offline", action="store_true")
    args, _ = p.parse_known_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    tickers = [t.upper() for t in args.tickers]
    bench = args.benchmark.upper()

    prices, src = load_close_panel(tickers + [bench], args.start, args.end, args.offline)
    prices = prices.ffill().dropna()
    assets = prices[tickers]
    rets = assets.pct_change().dropna()
    mu = rets.mean().values * TD                     # expected annual returns (historical)
    cov = rets.cov().values * TD
    vols = np.sqrt(np.diag(cov))
    k = len(tickers)
    print(f"\nData: {src} | {rets.index[0].date()} -> {rets.index[-1].date()}")
    print(pd.DataFrame({"Ann.Return": mu, "Ann.Vol": vols}, index=tickers).round(3).to_string())

    # --- Diversification demo
    w_eq = np.repeat(1 / k, k)
    r_eq, v_eq, s_eq = port_stats(w_eq, mu, cov, args.rf)
    print(f"\nEqual-weight: return {r_eq:.2%}, vol {v_eq:.2%} vs weighted-avg vol "
          f"{w_eq @ vols:.2%} -> diversification benefit {w_eq @ vols - v_eq:.2%}")

    # --- Monte Carlo frontier
    rng = np.random.default_rng(7)
    W = rng.dirichlet(np.ones(k), args.n)
    if args.max_weight < 1:
        W = W[(W <= args.max_weight).all(axis=1)]
    port_r = W @ mu
    port_v = np.sqrt(np.einsum("ij,jk,ik->i", W, cov, W))
    port_s = (port_r - args.rf) / port_v
    w_maxs, w_minv = W[port_s.argmax()], W[port_v.argmin()]

    # --- Closed-form global minimum variance (may include short positions)
    inv = np.linalg.inv(cov)
    ones = np.ones(k)
    w_gmv = inv @ ones / (ones @ inv @ ones)
    # --- Inverse-volatility (naive risk parity)
    w_iv = (1 / vols) / (1 / vols).sum()

    portfolios = {"Equal weight": w_eq, "Inverse vol": w_iv, "Min variance (MC)": w_minv,
                  "Max Sharpe (MC)": w_maxs, "GMV closed-form": w_gmv}
    wt = pd.DataFrame(portfolios, index=tickers)
    print("\nPortfolio weights:")
    print(wt.round(3).to_string())
    stats = pd.DataFrame({n: port_stats(w, mu, cov, args.rf) for n, w in portfolios.items()},
                         index=["Exp.Return", "Vol", "Sharpe"]).T
    print("\nIn-sample expected statistics:")
    print(stats.round(3).to_string())
    print("\nRisk contribution (% of portfolio variance):")
    rc = pd.DataFrame({n: risk_contributions(w, cov) for n, w in portfolios.items()
                       if n != "GMV closed-form"}, index=tickers)
    print((rc * 100).round(1).to_string())
    wt.round(4).to_csv(os.path.join(OUT_DIR, "weights.csv"))

    # --- Backtests
    curves = {
        "Equal wt (buy&hold)": backtest(assets, w_eq),
        "Equal wt (monthly rebal)": backtest(assets, w_eq, "ME"),
        "Max Sharpe (monthly rebal)": backtest(assets, w_maxs, "ME"),
        "Min var (monthly rebal)": backtest(assets, w_minv, "ME"),
        bench: prices[bench] / prices[bench].iloc[0],
    }
    summ = pd.DataFrame({n: summarize(c, args.rf) for n, c in curves.items()}).T
    print("\nBacktest (note: MC weights were chosen with hindsight - this is in-sample!):")
    print(summ.round(3).to_string())
    print("\nCorrelation matrix:")
    print(rets.corr().round(2).to_string())

    # --- Charts
    fig, ax = plt.subplots(figsize=(11, 7))
    sc = ax.scatter(port_v * 100, port_r * 100, c=port_s, cmap="viridis", s=4, alpha=0.6)
    fig.colorbar(sc, label="Sharpe ratio")
    for name, w, mk in [("Max Sharpe", w_maxs, "*"), ("Min variance", w_minv, "D"),
                        ("Equal weight", w_eq, "o"), ("Inverse vol", w_iv, "s")]:
        r_, v_, _ = port_stats(w, mu, cov, args.rf)
        ax.scatter(v_ * 100, r_ * 100, marker=mk, s=180, edgecolor="k", label=name)
    for i, t in enumerate(tickers):
        ax.scatter(vols[i] * 100, mu[i] * 100, marker="x", color="red")
        ax.annotate(t, (vols[i] * 100, mu[i] * 100))
    # Capital market line from rf through max-Sharpe portfolio
    r_m, v_m, s_m = port_stats(w_maxs, mu, cov, args.rf)
    xs = np.linspace(0, port_v.max() * 100, 50)
    ax.plot(xs, args.rf * 100 + s_m * xs, "k--", lw=1, label="Capital market line")
    ax.set_xlabel("Annualized volatility %")
    ax.set_ylabel("Annualized expected return %")
    ax.set_title(f"Efficient frontier - {len(W):,} random portfolios ({src})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p1 = os.path.join(OUT_DIR, "efficient_frontier.png")
    fig.savefig(p1, dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    for n, c in curves.items():
        ax.plot(c.index, c, lw=1.2, ls="--" if n == bench else "-", label=n)
    ax.set_title("Growth of $1 - portfolio backtests")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p2 = os.path.join(OUT_DIR, "portfolio_backtest.png")
    fig.savefig(p2, dpi=110)
    plt.close(fig)
    print("\nSaved:", p1, "\nSaved:", p2)


if __name__ == "__main__":
    main()

