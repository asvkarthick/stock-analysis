#!/usr/bin/env python3
"""
WEEK 11 - Backtesting Trading Strategies (the right way)
========================================================
Learning goals
  * Build a vectorized backtester: signal -> position -> strategy returns.
  * Avoid look-ahead bias by trading on the NEXT bar (position.shift(1)).
  * Include transaction costs and count trades.
  * Test three classic strategies: SMA crossover (trend), RSI mean reversion,
    Bollinger breakout; compare against buy-and-hold.
  * Optimize parameters in-sample, then validate out-of-sample (overfitting check).

Run
  python code/011-backtesting.py --ticker SPY --cost-bps 5
  python code/011-backtesting.py --ticker AAPL --offline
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
OUT_DIR = os.path.join(ROOT, "outputs", "week11")
TD = 252


def synthetic_ohlcv(ticker, start, end):
    idx = pd.bdate_range(start, end, name="Date")
    rng = np.random.default_rng(zlib.crc32(ticker.encode()))
    n = len(idx)
    # regime-switching drift so that trend strategies have something to find
    regime = np.repeat(rng.choice([-1, 1], size=n // 120 + 1, p=[0.35, 0.65]), 120)[:n]
    mu = 0.0006 * regime
    sigma = rng.uniform(0.010, 0.018)
    close = rng.uniform(50, 300) * np.exp(np.cumsum(rng.normal(mu, sigma, n)))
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


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


# ----------------------------------------------------------------------------
# Strategy signals: +1 long, 0 flat (long-only course; -1 would be short)
# ----------------------------------------------------------------------------
def sma_cross(close, fast=50, slow=200):
    return (close.rolling(fast).mean() > close.rolling(slow).mean()).astype(float)


def rsi_reversion(close, n=14, buy=30, sell=55):
    """Enter when RSI < buy, exit when RSI > sell (stateful signal)."""
    r = rsi(close, n)
    pos, state = [], 0.0
    for v in r:
        if state == 0 and v < buy:
            state = 1.0
        elif state == 1 and v > sell:
            state = 0.0
        pos.append(state)
    return pd.Series(pos, index=close.index)


def bollinger_breakout(close, n=20, k=2.0):
    """Long when price closes above upper band; exit when it falls below middle band."""
    mid = close.rolling(n).mean()
    up = mid + k * close.rolling(n).std()
    pos, state = [], 0.0
    for c, m, u in zip(close, mid, up):
        if state == 0 and c > u:
            state = 1.0
        elif state == 1 and c < m:
            state = 0.0
        pos.append(state)
    return pd.Series(pos, index=close.index)


def run_backtest(close, signal, cost_bps=5.0):
    """Vectorized backtest. Signal at close t -> position held during t+1."""
    ret = close.pct_change().fillna(0)
    position = signal.shift(1).fillna(0)                 # <-- prevents look-ahead bias
    trades = position.diff().abs().fillna(0)             # 1 = one side traded
    costs = trades * cost_bps / 10_000
    strat = position * ret - costs
    equity = (1 + strat).cumprod()
    return equity, strat, position, trades


def metrics(equity, strat, position, trades, rf=0.0):
    yrs = len(strat) / TD
    cagr = equity.iloc[-1] ** (1 / yrs) - 1
    vol = strat.std() * np.sqrt(TD)
    sharpe = (strat.mean() * TD - rf) / vol if vol > 0 else np.nan
    mdd = (equity / equity.cummax() - 1).min()
    # trade-level win rate: group consecutive in-market days
    in_mkt = position > 0
    trade_id = (in_mkt != in_mkt.shift()).cumsum()[in_mkt]
    trade_rets = (1 + strat[in_mkt]).groupby(trade_id).prod() - 1
    return {"CAGR": cagr, "Vol": vol, "Sharpe": sharpe, "MaxDD": mdd,
            "Exposure": position.mean(), "Trades": int(trades.sum() / 2),
            "WinRate": (trade_rets > 0).mean() if len(trade_rets) else np.nan,
            "Final $1": equity.iloc[-1]}


def main():
    p = argparse.ArgumentParser(description="Week 11: backtesting")
    p.add_argument("--ticker", default="SPY")
    p.add_argument("--start", default="2005-01-01")
    p.add_argument("--end", default=date.today().isoformat())
    p.add_argument("--cost-bps", type=float, default=5.0, help="cost per trade side, basis points")
    p.add_argument("--split", default="2018-01-01", help="in-sample / out-of-sample split date")
    p.add_argument("--offline", action="store_true")
    args, _ = p.parse_known_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    tk = args.ticker.upper()

    df, src = load_prices(tk, args.start, args.end, args.offline)
    close = df["Close"]
    print(f"\n{tk} ({src}) {close.index[0].date()} -> {close.index[-1].date()}, "
          f"cost {args.cost_bps} bps/side")

    strategies = {
        "Buy & hold": pd.Series(1.0, index=close.index),
        "SMA 50/200 cross": sma_cross(close, 50, 200),
        "RSI(14) reversion": rsi_reversion(close),
        "Bollinger breakout": bollinger_breakout(close),
    }
    results, curves = {}, {}
    for name, sig in strategies.items():
        eq, st, pos, tr = run_backtest(close, sig, args.cost_bps)
        results[name] = metrics(eq, st, pos, tr)
        curves[name] = eq
    res = pd.DataFrame(results).T
    print("\nFull-period results:")
    print(res.round(3).to_string())
    res.round(4).to_csv(os.path.join(OUT_DIR, f"{tk}_strategy_results.csv"))

    # Look-ahead bias demonstration
    sig = sma_cross(close, 50, 200)
    daily = close.pct_change().fillna(0)
    cheat = (sig * daily + 1).cumprod()                              # no shift = peeking
    print(f"\nLook-ahead demo 1 (SMA cross, forgot .shift(1)): honest final $ "
          f"{curves['SMA 50/200 cross'].iloc[-1]:.2f} vs buggy final $ {cheat.iloc[-1]:.2f}")
    # An extreme case: 'buy if today closes up' evaluated on today's return
    oracle_buggy = ((daily > 0).astype(float) * daily + 1).cumprod()
    oracle_honest, *_ = run_backtest(close, (daily > 0).astype(float), args.cost_bps)
    print(f"Look-ahead demo 2 ('long if today is up'): buggy final $ {oracle_buggy.iloc[-1]:,.0f} "
          f"vs honest final $ {oracle_honest.iloc[-1]:.2f}  <- impossible results = a bug")

    # In-sample optimization, out-of-sample validation
    split = pd.Timestamp(args.split)
    if close.index[0] < split < close.index[-1]:
        ins, oos = close[:split], close[split:]
        grid = []
        for fast in (10, 20, 50, 100):
            for slow in (50, 100, 150, 200, 250):
                if fast >= slow:
                    continue
                eq, st, pos, tr = run_backtest(ins, sma_cross(ins, fast, slow), args.cost_bps)
                m = metrics(eq, st, pos, tr)
                grid.append({"fast": fast, "slow": slow, "IS Sharpe": m["Sharpe"], "IS CAGR": m["CAGR"]})
        g = pd.DataFrame(grid).sort_values("IS Sharpe", ascending=False)
        best = g.iloc[0]
        print(f"\nIn-sample grid search (before {split.date()}), top 5:")
        print(g.head(5).round(3).to_string(index=False))
        # warm-up: compute signal on full data so OOS has its moving averages ready
        full_sig = sma_cross(close, int(best.fast), int(best.slow))
        eq, st, pos, tr = run_backtest(oos, full_sig[split:], args.cost_bps)
        m_oos = metrics(eq, st, pos, tr)
        bh = metrics(*run_backtest(oos, pd.Series(1.0, index=oos.index), args.cost_bps))
        print(f"\nOut-of-sample ({split.date()} ->) with best params "
              f"{int(best.fast)}/{int(best.slow)}: Sharpe {m_oos['Sharpe']:.2f}, "
              f"CAGR {m_oos['CAGR']:.2%}, MaxDD {m_oos['MaxDD']:.1%}")
        print(f"Buy & hold OOS                      : Sharpe {bh['Sharpe']:.2f}, "
              f"CAGR {bh['CAGR']:.2%}, MaxDD {bh['MaxDD']:.1%}")
        print("If OOS performance collapses vs in-sample, the parameters were overfit.")
        heat = g.pivot(index="fast", columns="slow", values="IS Sharpe")
    else:
        heat = None

    # Cost sensitivity
    print("\nCost sensitivity (SMA 50/200 final $1):")
    for c in (0, 5, 10, 25, 50):
        eq, *_ = run_backtest(close, sma_cross(close), c)
        print(f"  {c:>3} bps -> {eq.iloc[-1]:.2f}")

    fig, ax = plt.subplots(2, 1, figsize=(13, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for n, c in curves.items():
        ax[0].plot(c.index, c, lw=1.3 if n != "Buy & hold" else 2, label=n)
    ax[0].set_yscale("log")
    ax[0].set_title(f"{tk} strategy equity curves ({src}, {args.cost_bps} bps/side)")
    ax[0].legend()
    ax[0].grid(alpha=0.3, which="both")
    for n, c in curves.items():
        ax[1].plot(c.index, (c / c.cummax() - 1) * 100, lw=0.8, label=n)
    ax[1].set_title("Drawdown %")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    p1 = os.path.join(OUT_DIR, f"{tk}_equity_curves.png")
    fig.savefig(p1, dpi=110)
    plt.close(fig)
    print("\nSaved:", p1)

    if heat is not None:
        fig, ax = plt.subplots(figsize=(7, 5))
        im = ax.imshow(heat.values, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(range(len(heat.columns)), heat.columns)
        ax.set_yticks(range(len(heat.index)), heat.index)
        ax.set_xlabel("slow SMA")
        ax.set_ylabel("fast SMA")
        for i in range(heat.shape[0]):
            for j in range(heat.shape[1]):
                v = heat.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
        ax.set_title("In-sample Sharpe by parameter pair")
        fig.colorbar(im)
        fig.tight_layout()
        p2 = os.path.join(OUT_DIR, f"{tk}_param_heatmap.png")
        fig.savefig(p2, dpi=110)
        plt.close(fig)
        print("Saved:", p2)


if __name__ == "__main__":
    main()

