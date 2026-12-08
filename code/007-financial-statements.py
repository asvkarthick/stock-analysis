#!/usr/bin/env python3
"""
WEEK 7 - Fundamental Analysis I: Financial Statements and Ratios
================================================================
Learning goals
  * Pull the income statement, balance sheet and cash-flow statement with yfinance
    (annual and quarterly).
  * Navigate yfinance's layout: rows = line items, columns = fiscal period end dates.
  * Compute profitability, efficiency, liquidity, leverage and growth ratios.
  * Run a DuPont decomposition of ROE and compare several companies.

Run
  python code/007-financial-statements.py --tickers AAPL MSFT GOOGL
  python code/007-financial-statements.py --offline
"""
import argparse
import os
import zlib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(os.getcwd())))
OUT_DIR = os.path.join(ROOT, "outputs", "week07")

# yfinance line-item names change occasionally; we try several aliases.
ALIASES = {
    "revenue": ["Total Revenue", "Operating Revenue"],
    "cogs": ["Cost Of Revenue", "Reconciled Cost Of Revenue"],
    "gross_profit": ["Gross Profit"],
    "operating_income": ["Operating Income", "Total Operating Income As Reported"],
    "ebitda": ["EBITDA", "Normalized EBITDA"],
    "net_income": ["Net Income", "Net Income Common Stockholders"],
    "diluted_eps": ["Diluted EPS"],
    "interest_expense": ["Interest Expense", "Interest Expense Non Operating"],
    "total_assets": ["Total Assets"],
    "total_equity": ["Stockholders Equity", "Common Stock Equity",
                     "Total Equity Gross Minority Interest"],
    "current_assets": ["Current Assets"],
    "current_liabilities": ["Current Liabilities"],
    "inventory": ["Inventory"],
    "cash": ["Cash And Cash Equivalents",
             "Cash Cash Equivalents And Short Term Investments"],
    "total_debt": ["Total Debt"],
    "operating_cf": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
    "capex": ["Capital Expenditure"],
    "free_cf": ["Free Cash Flow"],
}


def synthetic_statements(ticker, years=4):
    """Fake but internally consistent statements in yfinance layout."""
    r = np.random.default_rng(zlib.crc32(ticker.encode()))
    cols = pd.to_datetime([f"{2025 - i}-12-31" for i in range(years)])   # newest first
    rev0 = r.uniform(20e9, 300e9)
    g = r.uniform(0.0, 0.15)
    rev = np.array([rev0 / (1 + g) ** i for i in range(years)]) * (1 + r.normal(0, 0.03, years))
    jitter = lambda base: base * (1 + r.normal(0, 0.06, years))   # year-to-year variation
    gm = jitter(r.uniform(0.35, 0.7))
    om = gm * jitter(r.uniform(0.35, 0.6))           # operating margin < gross margin
    nm = om * jitter(r.uniform(0.7, 0.85))           # net margin < operating margin
    assets = rev * r.uniform(0.8, 1.6) * (1 + r.normal(0, 0.04, years))
    equity = assets * r.uniform(0.3, 0.6)
    inc = pd.DataFrame({
        "Total Revenue": rev, "Cost Of Revenue": rev * (1 - gm), "Gross Profit": rev * gm,
        "Operating Income": rev * om, "EBITDA": rev * (om + 0.05),
        "Interest Expense": rev * 0.005, "Net Income": rev * nm,
        "Diluted EPS": rev * nm / 5e9}, index=cols).T
    bal = pd.DataFrame({
        "Total Assets": assets, "Stockholders Equity": equity,
        "Current Assets": assets * 0.35, "Current Liabilities": assets * 0.25,
        "Inventory": assets * 0.03, "Cash And Cash Equivalents": assets * 0.1,
        "Total Debt": assets * r.uniform(0.1, 0.3)}, index=cols).T
    ocf = rev * (nm + 0.06)
    capex = -rev * 0.05
    cf = pd.DataFrame({"Operating Cash Flow": ocf, "Capital Expenditure": capex,
                       "Free Cash Flow": ocf + capex}, index=cols).T
    return inc, bal, cf


def load_statements(ticker, offline=False, quarterly=False):
    if not offline:
        try:
            import yfinance as yf
            t = yf.Ticker(ticker)
            if quarterly:
                inc, bal, cf = t.quarterly_income_stmt, t.quarterly_balance_sheet, t.quarterly_cashflow
            else:
                inc, bal, cf = t.income_stmt, t.balance_sheet, t.cashflow
            if inc is not None and not inc.empty:
                return inc, bal, cf, "yfinance"
            print(f"[warn] No statements returned for {ticker}.")
        except Exception as exc:
            print(f"[warn] yfinance statements failed for {ticker}: {exc}")
    print(f"[info] Using SYNTHETIC statements for {ticker} (practice mode).")
    return (*synthetic_statements(ticker), "synthetic")


def get(df, key):
    """Return the first matching line item as a Series (NaN if absent)."""
    for name in ALIASES[key]:
        if df is not None and name in df.index:
            return df.loc[name].astype(float)
    cols = df.columns if df is not None else []
    return pd.Series(np.nan, index=cols, dtype=float)


def compute_ratios(inc, bal, cf):
    rev, ni = get(inc, "revenue"), get(inc, "net_income")
    gp, oi = get(inc, "gross_profit"), get(inc, "operating_income")
    assets, equity = get(bal, "total_assets"), get(bal, "total_equity")
    ca, cl = get(bal, "current_assets"), get(bal, "current_liabilities")
    inv, debt, cash = get(bal, "inventory").fillna(0), get(bal, "total_debt"), get(bal, "cash")
    ocf, capex, fcf = get(cf, "operating_cf"), get(cf, "capex"), get(cf, "free_cf")
    fcf = fcf.fillna(ocf + capex)
    ebitda, intexp = get(inc, "ebitda"), get(inc, "interest_expense")

    r = pd.DataFrame({
        "Revenue ($B)": rev / 1e9,
        "Net income ($B)": ni / 1e9,
        "Free cash flow ($B)": fcf / 1e9,
        "Gross margin": gp / rev,
        "Operating margin": oi / rev,
        "Net margin": ni / rev,
        "FCF margin": fcf / rev,
        "ROA": ni / assets,
        "ROE": ni / equity,
        "Asset turnover": rev / assets,
        "Equity multiplier": assets / equity,
        "Current ratio": ca / cl,
        "Quick ratio": (ca - inv) / cl,
        "Debt/Equity": debt / equity,
        "Net debt/EBITDA": (debt - cash) / ebitda,
        "Interest coverage": oi / intexp.abs(),
        "Cash conversion (OCF/NI)": ocf / ni,
    })
    r = r.sort_index()                              # oldest -> newest
    r["Revenue growth"] = r["Revenue ($B)"].pct_change()
    r["Net income growth"] = r["Net income ($B)"].pct_change()
    r.index = [d.strftime("%Y-%m") if hasattr(d, "strftime") else str(d) for d in r.index]
    return r


def main():
    p = argparse.ArgumentParser(description="Week 7: financial statements")
    p.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT", "GOOGL"])
    p.add_argument("--quarterly", action="store_true", help="use quarterly statements")
    p.add_argument("--offline", action="store_true")
    args, _ = p.parse_known_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    pd.set_option("display.width", 200)

    all_ratios, latest = {}, {}
    for tk in [t.upper() for t in args.tickers]:
        inc, bal, cf, src = load_statements(tk, args.offline, args.quarterly)
        print("\n" + "=" * 80 + f"\n{tk}  ({src}, {'quarterly' if args.quarterly else 'annual'})\n" + "=" * 80)
        print("Available income-statement rows (first 12):", list(inc.index[:12]))
        ratios = compute_ratios(inc, bal, cf)
        all_ratios[tk] = ratios
        latest[tk] = ratios.iloc[-1]
        print(ratios.T.round(3).to_string())

        # DuPont: ROE = net margin x asset turnover x equity multiplier
        last = ratios.iloc[-1]
        print(f"\nDuPont (latest): ROE {last['ROE']:.1%} = net margin {last['Net margin']:.1%}"
              f" x turnover {last['Asset turnover']:.2f} x leverage {last['Equity multiplier']:.2f}")
        inc.to_csv(os.path.join(OUT_DIR, f"{tk}_income_statement.csv"))
        bal.to_csv(os.path.join(OUT_DIR, f"{tk}_balance_sheet.csv"))
        cf.to_csv(os.path.join(OUT_DIR, f"{tk}_cash_flow.csv"))
        ratios.to_csv(os.path.join(OUT_DIR, f"{tk}_ratios.csv"))

    comp = pd.DataFrame(latest).T
    print("\n" + "=" * 80 + "\nPeer comparison (latest fiscal period)\n" + "=" * 80)
    show = ["Revenue ($B)", "Gross margin", "Operating margin", "Net margin", "ROE",
            "Current ratio", "Debt/Equity", "FCF margin", "Revenue growth"]
    print(comp[show].round(3).to_string())
    comp.to_csv(os.path.join(OUT_DIR, "peer_comparison.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for tk, rt in all_ratios.items():
        axes[0].plot(rt.index, rt["Revenue ($B)"], marker="o", label=tk)
        axes[1].plot(rt.index, rt["Operating margin"] * 100, marker="o", label=tk)
        axes[2].plot(rt.index, rt["ROE"] * 100, marker="o", label=tk)
    for a, t in zip(axes, ["Revenue ($B)", "Operating margin %", "ROE %"]):
        a.set_title(t)
        a.legend()
        a.grid(alpha=0.3)
        a.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "fundamentals_trends.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print("\nSaved CSVs and chart to", OUT_DIR)


if __name__ == "__main__":
    main()

