#!/usr/bin/env python3
"""
WEEK 8 - Fundamental Analysis II: Valuation Multiples and DCF
=============================================================
Learning goals
  * Read valuation multiples from yfinance: P/E, forward P/E, PEG, P/B, P/S, EV/EBITDA.
  * Rebuild enterprise value (EV) from market cap, debt and cash.
  * Estimate the cost of equity with CAPM and a WACC.
  * Build a two-stage discounted cash flow (DCF) model for free cash flow.
  * Run a sensitivity table (WACC x terminal growth) and a reverse DCF.

Run
  python code/008-valuation-dcf.py --ticker MSFT
  python code/008-valuation-dcf.py --ticker KO --growth 0.05 --terminal 0.025
  python code/008-valuation-dcf.py --offline
"""
import argparse
import os
import zlib

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(os.getcwd())))
OUT_DIR = os.path.join(ROOT, "outputs", "week08")


def synthetic_snapshot(ticker):
    r = np.random.default_rng(zlib.crc32(ticker.encode()))
    shares = r.uniform(1e9, 8e9)
    fcf = r.uniform(10e9, 80e9)
    price = fcf / shares * r.uniform(20, 40)
    eps = price / r.uniform(18, 35)
    return {
        "longName": f"{ticker} Synthetic Corp", "currentPrice": price,
        "sharesOutstanding": shares, "marketCap": price * shares,
        "totalDebt": fcf * r.uniform(0.5, 2.0), "totalCash": fcf * r.uniform(0.5, 1.5),
        "ebitda": fcf * 1.6, "totalRevenue": fcf * 4, "freeCashflow": fcf,
        "trailingEps": eps, "forwardEps": eps * 1.1, "bookValue": price / r.uniform(5, 15),
        "beta": r.uniform(0.7, 1.4), "earningsGrowth": r.uniform(0.03, 0.15),
        "dividendYield": r.uniform(0, 3), "_fcf_history": [fcf / 1.08**i for i in range(4)],
        "_interest_expense": fcf * 0.03,
    }


def load_snapshot(ticker, offline=False):
    if not offline:
        try:
            import yfinance as yf
            t = yf.Ticker(ticker)
            info = dict(t.info or {})
            if info.get("currentPrice") is None:
                info["currentPrice"] = t.fast_info["last_price"]
            cf = t.cashflow
            if cf is not None and "Free Cash Flow" in cf.index:
                info["_fcf_history"] = cf.loc["Free Cash Flow"].dropna().astype(float).tolist()
            inc = t.income_stmt
            for name in ("Interest Expense", "Interest Expense Non Operating"):
                if inc is not None and name in inc.index:
                    info["_interest_expense"] = abs(float(inc.loc[name].dropna().iloc[0]))
                    break
            if info.get("sharesOutstanding"):
                return info, "yfinance"
            print(f"[warn] Incomplete info for {ticker}.")
        except Exception as exc:
            print(f"[warn] yfinance failed for {ticker}: {exc}")
    print(f"[info] Using SYNTHETIC fundamentals for {ticker} (practice mode).")
    return synthetic_snapshot(ticker), "synthetic"


def safe_div(a, b):
    try:
        return a / b if a is not None and b not in (None, 0) else np.nan
    except TypeError:
        return np.nan


def dcf_value(fcf0, growth, years, wacc, terminal_g, fade=True):
    """Two-stage DCF. Stage 1: growth fades linearly toward terminal_g. Stage 2: Gordon growth."""
    if wacc <= terminal_g:
        return np.nan, None
    flows, f = [], fcf0
    for yr in range(1, years + 1):
        g = growth + (terminal_g - growth) * (yr - 1) / max(years - 1, 1) if fade else growth
        f *= 1 + g
        flows.append((yr, g, f, f / (1 + wacc) ** yr))
    tv = flows[-1][2] * (1 + terminal_g) / (wacc - terminal_g)
    pv_tv = tv / (1 + wacc) ** years
    table = pd.DataFrame(flows, columns=["Year", "Growth", "FCF", "PV of FCF"])
    return sum(x[3] for x in flows) + pv_tv, (table, tv, pv_tv)


def main():
    p = argparse.ArgumentParser(description="Week 8: valuation and DCF")
    p.add_argument("--ticker", default="MSFT")
    p.add_argument("--rf", type=float, default=0.042, help="risk-free rate (10y Treasury)")
    p.add_argument("--erp", type=float, default=0.05, help="equity risk premium")
    p.add_argument("--tax", type=float, default=0.21)
    p.add_argument("--growth", type=float, default=None, help="stage-1 FCF growth (default: estimate)")
    p.add_argument("--terminal", type=float, default=0.025, help="terminal growth")
    p.add_argument("--years", type=int, default=10)
    p.add_argument("--offline", action="store_true")
    args, _ = p.parse_known_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    tk = args.ticker.upper()

    info, src = load_snapshot(tk, args.offline)
    price = info.get("currentPrice")
    shares = info.get("sharesOutstanding")
    mcap = info.get("marketCap") or price * shares
    debt = info.get("totalDebt") or 0.0
    cash = info.get("totalCash") or 0.0
    ev = mcap + debt - cash

    print(f"\n{info.get('longName', tk)} ({tk}) - source: {src}")
    print("-" * 70)
    print(f"Price ${price:,.2f} | Shares {shares/1e9:,.2f}B | Market cap ${mcap/1e9:,.1f}B")
    print(f"Debt ${debt/1e9:,.1f}B | Cash ${cash/1e9:,.1f}B | Enterprise value ${ev/1e9:,.1f}B")

    print("\n1. Valuation multiples")
    pe = safe_div(price, info.get("trailingEps"))
    fpe = safe_div(price, info.get("forwardEps"))
    g_e = info.get("earningsGrowth")
    multiples = {
        "Trailing P/E": pe,
        "Forward P/E": fpe,
        "PEG (P/E / growth%)": safe_div(pe, g_e * 100 if g_e else None),
        "Price/Book": safe_div(price, info.get("bookValue")),
        "Price/Sales": safe_div(mcap, info.get("totalRevenue")),
        "EV/EBITDA": safe_div(ev, info.get("ebitda")),
        "EV/Sales": safe_div(ev, info.get("totalRevenue")),
        "FCF yield %": safe_div(info.get("freeCashflow"), mcap) * 100,
        "Earnings yield %": safe_div(100, pe),
    }
    for k, v in multiples.items():
        print(f"  {k:<22}: {v:8.2f}")

    print("\n2. Discount rate (WACC)")
    beta = info.get("beta") or 1.0
    ke = args.rf + beta * args.erp                                  # CAPM
    kd_pre = safe_div(info.get("_interest_expense"), debt) if debt else 0.0
    kd_pre = kd_pre if np.isfinite(kd_pre) and 0 < kd_pre < 0.15 else args.rf + 0.01
    kd = kd_pre * (1 - args.tax)
    we, wd = mcap / (mcap + debt), debt / (mcap + debt)
    wacc = we * ke + wd * kd
    print(f"  Cost of equity = rf {args.rf:.2%} + beta {beta:.2f} x ERP {args.erp:.2%} = {ke:.2%}")
    print(f"  After-tax cost of debt = {kd_pre:.2%} x (1 - {args.tax:.0%}) = {kd:.2%}")
    print(f"  Weights: equity {we:.1%}, debt {wd:.1%}  ->  WACC = {wacc:.2%}")

    print("\n3. Two-stage DCF on free cash flow")
    hist = [x for x in info.get("_fcf_history", []) if x and np.isfinite(x)]
    fcf0 = info.get("freeCashflow") or (hist[0] if hist else None)
    if not fcf0 or fcf0 <= 0:
        print("  Free cash flow is missing or negative - a FCF DCF is not meaningful here.")
        return
    if args.growth is not None:
        growth = args.growth
    elif len(hist) >= 2 and hist[-1] > 0:
        growth = float(np.clip((hist[0] / hist[-1]) ** (1 / (len(hist) - 1)) - 1, 0.0, 0.20))
    else:
        growth = 0.06
    print(f"  Base FCF ${fcf0/1e9:,.2f}B | stage-1 growth {growth:.1%} fading to "
          f"{args.terminal:.1%} over {args.years} years")
    ev_dcf, (table, tv, pv_tv) = dcf_value(fcf0, growth, args.years, wacc, args.terminal)
    print((table.assign(FCF=table["FCF"] / 1e9, **{"PV of FCF": table["PV of FCF"] / 1e9})
           .round(3).to_string(index=False)))
    equity_val = ev_dcf - debt + cash
    per_share = equity_val / shares
    print(f"\n  PV of stage-1 FCF : ${table['PV of FCF'].sum()/1e9:,.1f}B")
    print(f"  PV of terminal    : ${pv_tv/1e9:,.1f}B ({pv_tv/ev_dcf:.0%} of EV)")
    print(f"  DCF enterprise val: ${ev_dcf/1e9:,.1f}B  -> equity ${equity_val/1e9:,.1f}B")
    print(f"  Intrinsic value/share ${per_share:,.2f} vs price ${price:,.2f} "
          f"-> margin of safety {(per_share/price - 1):+.1%}")

    print("\n4. Sensitivity: value per share for WACC (rows) x terminal growth (cols)")
    waccs = np.round(np.arange(wacc - 0.02, wacc + 0.021, 0.01), 4)
    tgs = [0.015, 0.02, 0.025, 0.03, 0.035]
    sens = pd.DataFrame(index=[f"{w:.1%}" for w in waccs], columns=[f"{g:.1%}" for g in tgs], dtype=float)
    for w in waccs:
        for g in tgs:
            v, _ = dcf_value(fcf0, growth, args.years, w, g)
            sens.loc[f"{w:.1%}", f"{g:.1%}"] = (v - debt + cash) / shares if np.isfinite(v) else np.nan
    print(sens.round(2).to_string())
    sens.to_csv(os.path.join(OUT_DIR, f"{tk}_dcf_sensitivity.csv"))

    print("\n5. Reverse DCF: what stage-1 growth does today's price imply?")
    lo, hi = -0.10, 0.60
    for _ in range(100):                                      # bisection search
        mid = (lo + hi) / 2
        v, _ = dcf_value(fcf0, mid, args.years, wacc, args.terminal)
        if (v - debt + cash) / shares > price:
            hi = mid
        else:
            lo = mid
    print(f"  Market price implies ~{mid:.1%} starting FCF growth (fading to {args.terminal:.1%}).")
    print("  Ask yourself: is that growth realistic for this business?")
    table.to_csv(os.path.join(OUT_DIR, f"{tk}_dcf_projection.csv"), index=False)
    print("\nSaved CSVs to", OUT_DIR)


if __name__ == "__main__":
    main()

