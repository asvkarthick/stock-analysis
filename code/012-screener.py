#!/usr/bin/env python3
"""
WEEK 12 - Capstone: Multi-Factor Stock Screener and HTML Research Report
========================================================================
Learning goals
  * Combine everything from weeks 1-11 into one reusable pipeline.
  * Compute momentum, risk, trend, valuation, quality and growth factors per stock.
  * Standardize factors with cross-sectional z-scores and build a composite score.
  * Rank a universe of stocks and export a self-contained HTML report with charts.

Run
  python code/012-screener.py
  python code/012-screener.py --tickers AAPL MSFT NVDA AMZN META GOOGL JPM V UNH XOM KO PG
  python code/012-screener.py --offline

Output: outputs/week12/stock_screener_report.html (open in any browser)
"""
import argparse
import base64
import io
import os
import time
import zlib
from datetime import date, datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(os.getcwd())))
BENCHMARKS = {"SPY", "^GSPC", "QQQ", "^IXIC", "VOO", "IVV", "DIA", "^DJI", "VTI"}
OUT_DIR = os.path.join(ROOT, "outputs", "week12")
TD = 252

# factor -> (weight in composite, +1 if higher is better / -1 if lower is better)
FACTORS = {
    "Mom 12-1": (0.20, +1),
    "Sharpe 3y": (0.15, +1),
    "Vol 1y": (0.10, -1),
    "MaxDD 3y": (0.10, +1),        # MaxDD is negative; closer to 0 is better
    "Trend": (0.10, +1),
    "Fwd P/E": (0.10, -1),
    "ROE": (0.10, +1),
    "Profit margin": (0.075, +1),
    "Revenue growth": (0.075, +1),
}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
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
            beta = r.uniform(0.5, 1.6)
            ret = beta * mkt + r.normal(r.uniform(-0.0003, 0.0006), r.uniform(0.006, 0.016), len(idx))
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
            ok = [t for t in tickers if t in close.columns and close[t].notna().sum() > TD]
            dropped = sorted(set(tickers) - set(ok))
            if dropped:
                print(f"[warn] Dropping tickers with insufficient data: {dropped}")
            if ok:
                return close[ok], "yfinance"
        except Exception as exc:
            print(f"[warn] yf.download failed: {exc}")
    print("[info] Using SYNTHETIC data (practice mode).")
    return synthetic_close_panel(tickers, start, end), "synthetic"


def synthetic_info(t):
    r = np.random.default_rng(zlib.crc32(t.encode()) + 1)
    sectors = ["Technology", "Financial Services", "Healthcare", "Energy",
               "Consumer Defensive", "Communication Services", "Consumer Cyclical"]
    return {"shortName": f"{t} (synthetic)", "sector": sectors[r.integers(len(sectors))],
            "marketCap": r.uniform(5e10, 3e12), "forwardPE": r.uniform(10, 45),
            "trailingPE": r.uniform(12, 50), "returnOnEquity": r.uniform(0.05, 0.6),
            "profitMargins": r.uniform(0.05, 0.4), "revenueGrowth": r.uniform(-0.05, 0.3),
            "debtToEquity": r.uniform(10, 200), "dividendYield": r.uniform(0, 3.5),
            "recommendationKey": r.choice(["buy", "hold", "strong_buy"])}


def load_infos(tickers, offline=False):
    infos = {}
    if offline:
        return {t: synthetic_info(t) for t in tickers}
    import yfinance as yf
    for t in tickers:
        try:
            infos[t] = yf.Ticker(t).info or {}
            time.sleep(0.3)                    # be polite: avoid Yahoo rate limits
        except Exception as exc:
            print(f"[warn] info failed for {t}: {exc}")
            infos[t] = {}
    return infos


# ----------------------------------------------------------------------------
# Factors
# ----------------------------------------------------------------------------
def price_factors(px, bench_px, rf):
    r = px.pct_change().dropna()
    last3 = r.iloc[-3 * TD:]
    eq3 = (1 + last3).cumprod()
    rf_d = (1 + rf) ** (1 / TD) - 1
    b = bench_px.pct_change().reindex(r.index).dropna()
    rr = r.reindex(b.index)
    sma50, sma200 = px.rolling(50).mean().iloc[-1], px.rolling(200).mean().iloc[-1]
    last = px.iloc[-1]
    d = px.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    return {
        "Price": last,
        "Ret 1y": px.iloc[-1] / px.iloc[-TD] - 1 if len(px) > TD else np.nan,
        "Mom 12-1": px.iloc[-21] / px.iloc[-TD] - 1 if len(px) > TD else np.nan,   # skip last month
        "Vol 1y": r.iloc[-TD:].std() * np.sqrt(TD),
        "Sharpe 3y": (last3.mean() - rf_d) / last3.std() * np.sqrt(TD),
        "MaxDD 3y": (eq3 / eq3.cummax() - 1).min(),
        "Beta": rr.iloc[-3 * TD:].cov(b.iloc[-3 * TD:]) / b.iloc[-3 * TD:].var(),
        "Trend": float(last > sma50) + float(sma50 > sma200) + float(last > sma200),  # 0..3
        "RSI14": 100 - 100 / (1 + up / dn) if dn > 0 else 100.0,
        "% off 52w high": last / px.iloc[-TD:].max() - 1,
    }


def zscore(s):
    s = s.astype(float)
    s = s.clip(s.quantile(0.05), s.quantile(0.95))          # winsorize outliers
    sd = s.std()
    return (s - s.mean()) / sd if sd and np.isfinite(sd) else s * 0


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def build_report(table, prices, bench, src, path):
    top = table.index[:5].tolist()
    # Chart 1: composite score bar
    fig, ax = plt.subplots(figsize=(10, 0.4 * len(table) + 1.5))
    t = table["Score"].iloc[::-1]
    ax.barh(t.index, t.values, color=np.where(t.values >= 0, "#2e7d32", "#c62828"))
    ax.set_title("Composite factor score (z-score weighted)")
    ax.grid(alpha=0.3, axis="x")
    img_score = fig_to_base64(fig)
    # Chart 2: top-5 vs benchmark, last 3 years
    p3 = prices.iloc[-3 * TD:]
    fig, ax = plt.subplots(figsize=(10, 5))
    for c in top + [bench]:
        if c in p3:
            ax.plot(p3.index, p3[c] / p3[c].iloc[0], lw=2 if c == bench else 1.2,
                    ls="--" if c == bench else "-", label=c)
    ax.set_title(f"Top 5 vs {bench}: growth of $1 over ~3 years")
    ax.legend()
    ax.grid(alpha=0.3)
    img_perf = fig_to_base64(fig)
    # Chart 3: risk/return scatter
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(table["Vol 1y"] * 100, table["Ret 1y"] * 100, c=table["Score"], cmap="RdYlGn", s=90,
               edgecolor="k")
    for tk, row in table.iterrows():
        ax.annotate(tk, (row["Vol 1y"] * 100, row["Ret 1y"] * 100), fontsize=8)
    ax.set_xlabel("1y volatility %")
    ax.set_ylabel("1y return %")
    ax.set_title("Risk vs return (color = score)")
    ax.grid(alpha=0.3)
    img_scatter = fig_to_base64(fig)

    fmt = table.copy()
    pct_cols = ["Ret 1y", "Mom 12-1", "Vol 1y", "MaxDD 3y", "% off 52w high", "ROE",
                "Profit margin", "Revenue growth"]
    for c in pct_cols:
        fmt[c] = fmt[c].map(lambda v: f"{v:.1%}" if pd.notna(v) else "n/a")
    for c in ["Price", "Sharpe 3y", "Beta", "RSI14", "Fwd P/E", "Score"]:
        fmt[c] = fmt[c].map(lambda v: f"{v:.2f}" if pd.notna(v) else "n/a")
    fmt["Trend"] = fmt["Trend"].map(lambda v: "&#9650;" * int(v) if pd.notna(v) else "")
    fmt["Mkt cap ($B)"] = fmt["Mkt cap ($B)"].map(lambda v: f"{v:,.0f}" if pd.notna(v) else "n/a")
    cols = ["Name", "Sector", "Score", "Price", "Ret 1y", "Mom 12-1", "Vol 1y", "Sharpe 3y",
            "MaxDD 3y", "Beta", "Trend", "RSI14", "% off 52w high", "Fwd P/E", "ROE",
            "Profit margin", "Revenue growth", "Mkt cap ($B)", "Analysts"]
    html_table = fmt[cols].to_html(classes="tbl", escape=False, border=0)
    weights = "".join(f"<li><b>{k}</b>: weight {w:.0%}, {'higher' if s > 0 else 'lower'} is better</li>"
                      for k, (w, s) in FACTORS.items())
    warn = ("<p class='warn'>Synthetic practice data was used - numbers are NOT real.</p>"
            if src == "synthetic" else "")
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Stock Screener Report</title>
<style>
body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:1300px;margin:30px auto;padding:0 20px;color:#1d2433}}
h1{{margin-bottom:4px}} .sub{{color:#667}} .warn{{background:#fff3cd;padding:10px;border-radius:6px}}
.tbl{{border-collapse:collapse;font-size:12.5px;width:100%}} .tbl th{{background:#1d2433;color:#fff;padding:6px;position:sticky;top:0}}
.tbl td{{padding:5px 6px;border-bottom:1px solid #e3e6ee;text-align:right}} .tbl tr:nth-child(even){{background:#f6f8fb}}
.tbl td:nth-child(2),.tbl td:nth-child(3){{text-align:left}} .grid{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}
img{{max-width:100%;border:1px solid #e3e6ee;border-radius:6px}} .card{{background:#f6f8fb;padding:14px 18px;border-radius:8px}}
</style></head><body>
<h1>Multi-Factor Stock Screener</h1>
<p class="sub">Generated {datetime.now():%Y-%m-%d %H:%M} &middot; data source: {src} &middot;
benchmark: {bench} &middot; universe: {len(table)} stocks</p>{warn}
<div class="card"><b>Top ranked:</b> {", ".join(top)}</div>
<h2>Ranking</h2><div style="overflow-x:auto">{html_table}</div>
<h2>Charts</h2><img src="data:image/png;base64,{img_score}">
<div class="grid"><img src="data:image/png;base64,{img_perf}"><img src="data:image/png;base64,{img_scatter}"></div>
<h2>Methodology</h2><div class="card"><ul>{weights}</ul>
<p>Each factor is winsorized (5th/95th pct) and converted to a cross-sectional z-score; the composite
is the weighted sum of signed z-scores. Missing factors count as 0 (neutral). Trend = count of
(price&gt;SMA50, SMA50&gt;SMA200, price&gt;SMA200).</p>
<p><b>Educational use only - not investment advice.</b> Past performance does not predict future returns.</p></div>
</body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


def main():
    p = argparse.ArgumentParser(description="Week 12: capstone screener + report")
    p.add_argument("--tickers", nargs="+",
                   default=["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "V",
                            "UNH", "JNJ", "XOM", "KO", "PG", "COST", "HD"])
    p.add_argument("--benchmark", default="SPY")
    p.add_argument("--start", default=None, help="default: 4 years ago")
    p.add_argument("--end", default=date.today().isoformat())
    p.add_argument("--rf", type=float, default=0.04)
    p.add_argument("--offline", action="store_true")
    args, _ = p.parse_known_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    start = args.start or (pd.Timestamp(args.end) - pd.DateOffset(years=4)).date().isoformat()
    tickers = list(dict.fromkeys(t.upper() for t in args.tickers))
    bench = args.benchmark.upper()

    print(f"Downloading prices for {len(tickers)} stocks + {bench} ...")
    prices, src = load_close_panel(tickers + [bench], start, args.end, args.offline)
    prices = prices.ffill()
    if bench not in prices:
        raise SystemExit(f"Benchmark {bench} has no data - cannot continue.")
    tickers = [t for t in tickers if t in prices]
    print("Fetching fundamentals ...")
    infos = load_infos(tickers, args.offline or src == "synthetic")

    rows = {}
    for t in tickers:
        f = price_factors(prices[t].dropna(), prices[bench], args.rf)
        i = infos.get(t, {})
        f.update({
            "Name": i.get("shortName", t), "Sector": i.get("sector", "n/a"),
            "Mkt cap ($B)": (i.get("marketCap") or np.nan) / 1e9,
            "Fwd P/E": i.get("forwardPE") if (i.get("forwardPE") or -1) > 0 else np.nan,
            "ROE": i.get("returnOnEquity", np.nan),
            "Profit margin": i.get("profitMargins", np.nan),
            "Revenue growth": i.get("revenueGrowth", np.nan),
            "Analysts": i.get("recommendationKey", "n/a"),
        })
        rows[t] = f
    table = pd.DataFrame(rows).T
    for c in FACTORS:
        table[c] = pd.to_numeric(table[c], errors="coerce")

    score = pd.Series(0.0, index=table.index)
    for c, (w, sign) in FACTORS.items():
        score += w * sign * zscore(table[c]).fillna(0)
    table["Score"] = score
    table = table.sort_values("Score", ascending=False)

    show = ["Score", "Ret 1y", "Mom 12-1", "Vol 1y", "Sharpe 3y", "MaxDD 3y", "Trend", "Fwd P/E", "ROE"]
    print(f"\nRanking ({src}):")
    print(table[show].astype(float).round(3).to_string())
    print("\nSector counts in top 5:", table.head(5)["Sector"].value_counts().to_dict())

    csv = os.path.join(OUT_DIR, "screener_results.csv")
    table.to_csv(csv)
    html_path = os.path.join(OUT_DIR, "stock_screener_report.html")
    build_report(table, prices, bench, src, html_path)
    print(f"\nSaved: {csv}\nSaved: {html_path}  <- open this in your browser")


if __name__ == "__main__":
    main()

