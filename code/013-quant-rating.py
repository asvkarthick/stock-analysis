#!/usr/bin/env python3
"""
WEEK 13 - Quant Rating Engine (Seeking Alpha-style) with yfinance
=================================================================
Learning goals
  * Build a sector-relative, multi-factor quant rating like Seeking Alpha's.
  * Grade every stock A+..F on Value, Growth, Profitability, Momentum and
    EPS Revisions against its sector peers.
  * Combine the grades (plus size and risk) into a 1.0-5.0 Quant Score and a
    Strong Buy / Buy / Hold / Sell / Strong Sell rating, with "weakest link" caps.
  * Compare the result with Seeking Alpha's own Quant Ratings.

Run
  python code/013-quant-rating.py AAPL MSFT NVDA
  python code/013-quant-rating.py AAPL JPM XOM --peers 25
  python code/013-quant-rating.py AAPL MSFT --compare data/sa_quant_ratings.csv
  python code/013-quant-rating.py AAPL MSFT --save-snapshot outputs/week13/snapshot.json
  python code/013-quant-rating.py AAPL MSFT --snapshot outputs/week13/snapshot.json
  python code/013-quant-rating.py --offline            # synthetic data, no network

Output: outputs/week13/quant_ratings.csv and outputs/week13/quant_rating_report.html

This is an educational re-implementation. Seeking Alpha does not publish its
exact metrics, weights or cut-offs, so ratings will not match theirs exactly.
Not investment advice.
"""
import argparse
import html
import json
import math
import os
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, "outputs", "week13")
CACHE_DIR = os.path.join(ROOT, ".cache", "quant")
BENCHMARK = "SPY"
TD = 252

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
# metric -> +1 if higher is better, -1 if lower is better
FACTORS = {
    "value": {
        "pe_fwd": -1, "pe_ttm": -1, "peg": -1, "ev_ebitda": -1,
        "ev_sales": -1, "ps_ttm": -1, "pb": -1, "p_fcf": -1,
    },
    "growth": {
        "rev_growth_yoy": +1, "eps_growth_yoy": +1, "rev_growth_fwd": +1,
        "eps_growth_fwd": +1, "rev_cagr_3y": +1, "ebitda_growth_yoy": +1,
    },
    "profitability": {
        "gross_margin": +1, "ebitda_margin": +1, "op_margin": +1,
        "net_margin": +1, "roe": +1, "roa": +1, "fcf_margin": +1,
    },
    "momentum": {
        "ret_1m": +1, "ret_3m": +1, "ret_6m": +1, "ret_9m": +1,
        "ret_12m": +1, "px_vs_sma50": +1, "px_vs_sma200": +1,
    },
    "revisions": {
        "eps_up_down_30d": +1, "eps_chg_fy1_90d": +1, "eps_chg_fy2_90d": +1,
        "eps_chg_q1_30d": +1, "rev_chg_fy1": +1,
    },
}
# Multiples where a negative value means losses (worst, not "cheap")
NEG_IS_WORST = {"pe_fwd", "pe_ttm", "peg", "ev_ebitda", "p_fcf"}

WEIGHTS = {"value": 0.15, "growth": 0.15, "profitability": 0.20,
           "momentum": 0.25, "revisions": 0.25}
RISK_PENALTY = 4.0       # points (0-100 scale) for the most volatile stock in a sector
SIZE_TILT = 2.0          # points for the largest company in the universe
SCORE_SLOPE = 1.2        # Quant Score = 3 + SCORE_SLOPE * z(composite)
MIN_METRIC_SHARE = 0.4   # factor needs at least 40% of its metrics present

# percentile lower bound -> letter grade (sector-relative)
GRADE_CUTS = [(97, "A+"), (90, "A"), (83, "A-"), (75, "B+"), (65, "B"),
              (55, "B-"), (45, "C+"), (35, "C"), (25, "C-"), (15, "D+"),
              (8, "D"), (3, "D-"), (0, "F")]
GRADE_ORDER = [g for _, g in GRADE_CUTS][::-1]          # F .. A+
# Seeking Alpha "weakest link" rule: D+ or worse on growth / momentum /
# revisions, or D- or worse on value / profitability -> capped at Hold.
CAP_RULES = {"growth": "D+", "momentum": "D+", "revisions": "D+",
             "value": "D-", "profitability": "D-"}
HOLD_CAP = 3.49
RATING_BANDS = [(4.5, "Strong Buy"), (3.5, "Buy"), (2.5, "Hold"),
                (1.5, "Sell"), (0.0, "Strong Sell")]

INFO_KEYS = [
    "shortName", "quoteType", "sector", "sectorKey", "industry", "marketCap",
    "currentPrice", "forwardPE", "trailingPE", "pegRatio", "trailingPegRatio",
    "enterpriseToEbitda", "enterpriseToRevenue", "priceToSalesTrailing12Months",
    "priceToBook", "freeCashflow", "operatingCashflow", "totalRevenue", "ebitda",
    "revenueGrowth", "earningsGrowth", "earningsQuarterlyGrowth",
    "grossMargins", "ebitdaMargins", "operatingMargins", "profitMargins",
    "returnOnEquity", "returnOnAssets", "beta", "numberOfAnalystOpinions",
    "recommendationMean", "dividendYield",
]

# Fallback peer lists (Yahoo sector keys). Used when yf.Sector() is unavailable.
SECTOR_PEERS = {
    "technology": "AAPL MSFT NVDA AVGO ORCL CRM ADBE AMD CSCO ACN IBM INTC QCOM TXN NOW MU",
    "communication-services": "GOOGL META NFLX DIS TMUS VZ T CMCSA CHTR EA TTWO WBD OMC LYV",
    "consumer-cyclical": "AMZN TSLA HD MCD LOW NKE SBUX BKNG TJX CMG ORLY GM F ROST MAR",
    "financial-services": "JPM BAC WFC GS MS C SCHW BLK AXP SPGI V MA PGR CB MMC",
    "energy": "XOM CVX COP EOG SLB OXY PSX MPC VLO WMB KMI OKE HAL DVN FANG",
    "healthcare": "JNJ LLY UNH MRK ABBV PFE TMO ABT DHR AMGN BMY GILD ISRG CVS MDT",
    "consumer-defensive": "KO PEP PG WMT COST PM MO MDLZ CL KMB GIS KHC HSY STZ TGT",
    "industrials": "GE CAT HON UNP RTX LMT DE BA UPS ETN ADP WM GD NOC MMM",
    "basic-materials": "LIN SHW APD ECL FCX NEM DOW DD NUE PPG VMC MLM ALB CF MOS",
    "real-estate": "PLD AMT EQIX SPG O PSA CCI WELL DLR VICI AVB EQR EXR ARE IRM",
    "utilities": "NEE SO DUK AEP SRE D EXC XEL PEG ED WEC EIX PCG ETR AWK",
}
SECTOR_PEERS = {k: v.split() for k, v in SECTOR_PEERS.items()}


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def fnum(x):
    """Convert to float; return NaN for None/strings/inf."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def safe_div(a, b):
    a, b = fnum(a), fnum(b)
    if math.isnan(a) or math.isnan(b) or b == 0:
        return float("nan")
    return a / b


def to_grade(pct):
    if pct is None or (isinstance(pct, float) and math.isnan(pct)):
        return "NA"
    for cut, g in GRADE_CUTS:
        if pct >= cut:
            return g
    return "F"


def grade_rank(g):
    return GRADE_ORDER.index(g) if g in GRADE_ORDER else -1


def to_rating(score):
    if score is None or math.isnan(score):
        return "Not Rated"
    for cut, label in RATING_BANDS:
        if score >= cut:
            return label
    return "Strong Sell"


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------
# Data layer.  A "raw" record is plain JSON so it can be cached / snapshotted:
#   {"ticker", "info": {...}, "close": {"dates": [...], "values": [...]},
#    "eps_trend": {period: {col: v}}, "eps_revisions": {...},
#    "earnings_estimate": {...}, "revenue_estimate": {...},
#    "revenue_annual": [newest, ..., oldest], "ebitda_annual": [...]}
# ----------------------------------------------------------------------------
def _df_to_dict(df):
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return {}
    out = {}
    for idx, row in df.iterrows():
        out[str(idx)] = {str(c): fnum(v) for c, v in row.items()}
    return out


def _stmt_row(df, names):
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return []
    for n in names:
        if n in df.index:
            s = df.loc[n]
            s = s[sorted(s.index, reverse=True)] if len(s.index) else s
            return [fnum(v) for v in s.values]
    return []


def fetch_raw_yf(ticker, period="2y"):
    """Download everything the engine needs for one ticker with yfinance."""
    import yfinance as yf
    t = yf.Ticker(ticker)
    rec = {"ticker": ticker, "fetched": datetime.now().isoformat(timespec="seconds")}
    info = {}
    try:
        info = t.info or {}
    except Exception as e:  # noqa: BLE001
        log(f"  {ticker}: info failed ({e})")
    rec["info"] = {k: info.get(k) for k in INFO_KEYS}
    try:
        h = t.history(period=period, auto_adjust=True)
        c = h["Close"].dropna()
        rec["close"] = {"dates": [d.strftime("%Y-%m-%d") for d in c.index],
                        "values": [round(float(v), 4) for v in c.values]}
    except Exception as e:  # noqa: BLE001
        log(f"  {ticker}: history failed ({e})")
        rec["close"] = {"dates": [], "values": []}
    for attr in ("eps_trend", "eps_revisions", "earnings_estimate", "revenue_estimate"):
        try:
            rec[attr] = _df_to_dict(getattr(t, attr))
        except Exception:  # noqa: BLE001
            rec[attr] = {}
    try:
        inc = t.income_stmt
        rec["revenue_annual"] = _stmt_row(inc, ["Total Revenue", "Operating Revenue"])
        rec["ebitda_annual"] = _stmt_row(inc, ["EBITDA", "Normalized EBITDA"])
    except Exception:  # noqa: BLE001
        rec["revenue_annual"], rec["ebitda_annual"] = [], []
    return rec


def load_raw(tickers, use_cache=True, workers=4, pause=0.3):
    """Fetch tickers in parallel with a per-day disk cache."""
    day_dir = os.path.join(CACHE_DIR, date.today().isoformat())
    os.makedirs(day_dir, exist_ok=True)
    out = {}

    def one(tk):
        path = os.path.join(day_dir, f"{tk}.json")
        if use_cache and os.path.exists(path):
            with open(path) as f:
                return tk, json.load(f)
        rec = None
        for attempt in range(3):
            try:
                rec = fetch_raw_yf(tk)
                break
            except Exception as e:  # noqa: BLE001
                log(f"  {tk}: attempt {attempt + 1} failed ({e})")
                time.sleep(2 * (attempt + 1))
        time.sleep(pause)
        if rec and rec.get("close", {}).get("values"):
            with open(path, "w") as f:
                json.dump(rec, f)
        return tk, rec

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for tk, rec in ex.map(one, tickers):
            if rec:
                out[tk] = rec
    return out


def sector_peers(sector_key, n_peers):
    """Peers for a Yahoo sector key: yf.Sector top companies, else fallback list."""
    peers = []
    try:
        import yfinance as yf
        tc = yf.Sector(sector_key).top_companies
        if tc is not None and len(tc):
            peers = [str(s) for s in tc.index[:n_peers]]
    except Exception:  # noqa: BLE001
        peers = []
    if not peers:
        peers = SECTOR_PEERS.get(sector_key, [])[:n_peers]
    return [p.replace(".", "-") for p in peers]


# ----------------------------------------------------------------------------
# Synthetic data (offline mode / tests)
# ----------------------------------------------------------------------------
def synthetic_raw(ticker, sector_key="technology", n_days=TD + 60):
    r = np.random.default_rng(zlib.crc32(ticker.encode()))
    end = date.today()
    idx = pd.bdate_range(end=end, periods=n_days)
    drift = r.uniform(-0.0008, 0.0015)
    vol = r.uniform(0.008, 0.025)
    px = r.uniform(30, 400) * np.exp(np.cumsum(r.normal(drift, vol, n_days)))
    rev = r.uniform(5e9, 3e11)
    g = r.uniform(-0.10, 0.40)
    margin = r.uniform(-0.05, 0.45)
    mcap = rev * r.uniform(1, 12)
    eps_now = r.uniform(0.5, 12)
    up, dn = int(r.integers(0, 15)), int(r.integers(0, 12))
    eps90 = eps_now * (1 + r.uniform(-0.10, 0.10))
    info = {
        "shortName": f"{ticker} Corp (synthetic)", "quoteType": "EQUITY",
        "sector": sector_key.replace("-", " ").title(), "sectorKey": sector_key,
        "industry": "Synthetic", "marketCap": mcap, "currentPrice": float(px[-1]),
        "forwardPE": float(r.uniform(-10, 60)), "trailingPE": float(r.uniform(5, 70)),
        "pegRatio": None, "trailingPegRatio": float(r.uniform(0.5, 4)),
        "enterpriseToEbitda": float(r.uniform(4, 45)),
        "enterpriseToRevenue": float(r.uniform(0.5, 20)),
        "priceToSalesTrailing12Months": float(r.uniform(0.5, 20)),
        "priceToBook": float(r.uniform(0.8, 40)),
        "freeCashflow": rev * margin * 0.8, "operatingCashflow": rev * margin,
        "totalRevenue": rev, "ebitda": rev * (margin + 0.08),
        "revenueGrowth": g, "earningsGrowth": g * r.uniform(0.5, 2),
        "earningsQuarterlyGrowth": g, "grossMargins": margin + 0.25,
        "ebitdaMargins": margin + 0.08, "operatingMargins": margin,
        "profitMargins": margin * 0.8, "returnOnEquity": margin * r.uniform(0.5, 3),
        "returnOnAssets": margin * r.uniform(0.2, 0.8), "beta": float(r.uniform(0.5, 1.8)),
        "numberOfAnalystOpinions": int(r.integers(3, 50)), "recommendationMean": 2.0,
        "dividendYield": None,
    }
    periods = ["0q", "+1q", "0y", "+1y"]
    return {
        "ticker": ticker, "fetched": "synthetic", "info": info,
        "close": {"dates": [d.strftime("%Y-%m-%d") for d in idx],
                  "values": [round(float(v), 4) for v in px]},
        "eps_trend": {p: {"current": eps_now * (1 + i * 0.1), "7daysAgo": eps_now,
                          "30daysAgo": eps_now * (1 + i * 0.1) * 0.99,
                          "60daysAgo": eps90, "90daysAgo": eps90 * (1 + i * 0.1)}
                      for i, p in enumerate(periods)},
        "eps_revisions": {p: {"upLast7days": up // 2, "upLast30days": up,
                              "downLast30days": dn, "downLast7Days": dn // 2}
                          for p in periods},
        "earnings_estimate": {p: {"avg": eps_now, "numberOfAnalysts": 20,
                                  "growth": g * r.uniform(0.5, 1.5)} for p in periods},
        "revenue_estimate": {p: {"avg": rev, "numberOfAnalysts": 20,
                                 "growth": g * r.uniform(0.6, 1.2)} for p in periods},
        "revenue_annual": [rev, rev / (1 + g), rev / (1 + g) ** 2, rev / (1 + g) ** 3],
        "ebitda_annual": [rev * (margin + 0.08), rev / (1 + g) * (margin + 0.06)],
    }


def synthetic_universe(tickers):
    keys = list(SECTOR_PEERS)
    out = {}
    for tk in tickers:
        sector = next((k for k, v in SECTOR_PEERS.items() if tk in v),
                      keys[zlib.crc32(tk.encode()) % len(keys)])
        for p in [tk] + SECTOR_PEERS.get(sector, []):
            if p not in out:
                out[p] = synthetic_raw(p, sector)
    out[BENCHMARK] = synthetic_raw(BENCHMARK, "etf")
    out[BENCHMARK]["info"]["quoteType"] = "ETF"
    return out


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def close_series(rec):
    c = rec.get("close") or {}
    if not c.get("values"):
        return pd.Series(dtype=float)
    return pd.Series(c["values"], index=pd.to_datetime(c["dates"])).sort_index()


def trailing_return(s, days):
    if len(s) <= days:
        return float("nan")
    return float(s.iloc[-1] / s.iloc[-1 - days] - 1)


def price_metrics(close, bench=None):
    """Momentum metrics. Returns are excess vs. benchmark when bench is given."""
    m = {}
    for name, d in [("ret_1m", 21), ("ret_3m", 63), ("ret_6m", 126),
                    ("ret_9m", 189), ("ret_12m", 252)]:
        r = trailing_return(close, d)
        if bench is not None and len(bench):
            r = r - trailing_return(bench, d)
        m[name] = r
    for n in (50, 200):
        m[f"px_vs_sma{n}"] = (float(close.iloc[-1] / close.iloc[-n:].mean() - 1)
                              if len(close) >= n else float("nan"))
    rets = np.log(close).diff().dropna().iloc[-TD:]
    m["vol_1y"] = float(rets.std() * math.sqrt(TD)) if len(rets) > 20 else float("nan")
    return m


def _get(d, period, *cols):
    row = (d or {}).get(period) or {}
    lower = {k.lower(): v for k, v in row.items()}
    for c in cols:
        if c.lower() in lower:
            return fnum(lower[c.lower()])
    return float("nan")


def revision_metrics(rec):
    rv, tr, re_ = rec.get("eps_revisions"), rec.get("eps_trend"), rec.get("revenue_estimate")
    # Net up/down revisions over 30 days, normalised by analyst count.
    nets, n_tot = 0.0, 0.0
    for p in ("0q", "+1q", "0y", "+1y"):
        up, dn = _get(rv, p, "upLast30days"), _get(rv, p, "downLast30days")
        if not math.isnan(up) or not math.isnan(dn):
            nets += (0 if math.isnan(up) else up) - (0 if math.isnan(dn) else dn)
            n_tot += (0 if math.isnan(up) else up) + (0 if math.isnan(dn) else dn)
    n_an = fnum((rec.get("info") or {}).get("numberOfAnalystOpinions"))
    denom = max(n_an if not math.isnan(n_an) else 0, n_tot, 1)
    m = {"eps_up_down_30d": nets / denom if (n_tot or not math.isnan(n_an)) else float("nan")}

    def pct_chg(period, ago):
        cur, old = _get(tr, period, "current"), _get(tr, period, ago)
        if math.isnan(cur) or math.isnan(old) or old == 0:
            return float("nan")
        return (cur - old) / abs(old)

    m["eps_chg_fy1_90d"] = pct_chg("0y", "90daysAgo")
    m["eps_chg_fy2_90d"] = pct_chg("+1y", "90daysAgo")
    m["eps_chg_q1_30d"] = pct_chg("0q", "30daysAgo")
    # Revenue estimate dispersion-adjusted growth proxy (yfinance has no revenue trend):
    # next-year expected growth minus this-year expected growth -> acceleration.
    g0, g1 = _get(re_, "0y", "growth"), _get(re_, "+1y", "growth")
    m["rev_chg_fy1"] = g1 - g0 if not (math.isnan(g0) or math.isnan(g1)) else float("nan")
    return m


def fundamental_metrics(rec):
    i = rec.get("info") or {}
    peg = fnum(i.get("pegRatio"))
    if math.isnan(peg):
        peg = fnum(i.get("trailingPegRatio"))
    m = {
        "pe_fwd": fnum(i.get("forwardPE")),
        "pe_ttm": fnum(i.get("trailingPE")),
        "peg": peg,
        "ev_ebitda": fnum(i.get("enterpriseToEbitda")),
        "ev_sales": fnum(i.get("enterpriseToRevenue")),
        "ps_ttm": fnum(i.get("priceToSalesTrailing12Months")),
        "pb": fnum(i.get("priceToBook")),
        "p_fcf": safe_div(i.get("marketCap"), i.get("freeCashflow")),
        "rev_growth_yoy": fnum(i.get("revenueGrowth")),
        "eps_growth_yoy": fnum(i.get("earningsGrowth")),
        "rev_growth_fwd": _get(rec.get("revenue_estimate"), "+1y", "growth"),
        "eps_growth_fwd": _get(rec.get("earnings_estimate"), "+1y", "growth"),
        "gross_margin": fnum(i.get("grossMargins")),
        "ebitda_margin": fnum(i.get("ebitdaMargins")),
        "op_margin": fnum(i.get("operatingMargins")),
        "net_margin": fnum(i.get("profitMargins")),
        "roe": fnum(i.get("returnOnEquity")),
        "roa": fnum(i.get("returnOnAssets")),
        "fcf_margin": safe_div(i.get("freeCashflow"), i.get("totalRevenue")),
    }
    if math.isnan(m["eps_growth_yoy"]):
        m["eps_growth_yoy"] = fnum(i.get("earningsQuarterlyGrowth"))
    # A positive multiple with negative earnings is meaningless; P/B on negative
    # book value likewise.
    if m["pb"] < 0:
        m["pb"] = float("nan")
    rev = [v for v in rec.get("revenue_annual") or [] if not math.isnan(v)]
    m["rev_cagr_3y"] = ((rev[0] / rev[3]) ** (1 / 3) - 1
                        if len(rev) >= 4 and rev[3] > 0 and rev[0] > 0 else float("nan"))
    eb = [v for v in rec.get("ebitda_annual") or [] if not math.isnan(v)]
    m["ebitda_growth_yoy"] = ((eb[0] - eb[1]) / abs(eb[1])
                              if len(eb) >= 2 and eb[1] != 0 else float("nan"))
    return m


def build_metric_table(raw):
    bench = close_series(raw[BENCHMARK]) if BENCHMARK in raw else None
    rows = []
    for tk, rec in raw.items():
        if tk == BENCHMARK:
            continue
        info = rec.get("info") or {}
        close = close_series(rec)
        if close.empty:
            log(f"  {tk}: no price history - skipped")
            continue
        row = {"ticker": tk, "name": info.get("shortName") or tk,
               "sector": info.get("sector") or "Unknown",
               "sector_key": info.get("sectorKey") or "unknown",
               "quote_type": info.get("quoteType") or "",
               "market_cap": fnum(info.get("marketCap")),
               "price": float(close.iloc[-1]),
               "n_analysts": fnum(info.get("numberOfAnalystOpinions")),
               "beta": fnum(info.get("beta"))}
        row.update(fundamental_metrics(rec))
        row.update(price_metrics(close, bench))
        row.update(revision_metrics(rec))
        rows.append(row)
    return pd.DataFrame(rows).set_index("ticker")


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
def sector_percentile(df, col, sign):
    """Percentile (0-100) of a metric within each sector; higher = better."""
    x = df[col].astype(float).copy()
    if col in NEG_IS_WORST:
        x = x.where(~(x <= 0), np.inf)          # losses -> worst valuation
    def rank_group(s):
        valid = s.dropna()
        if valid.empty:
            return s * np.nan
        finite = valid[np.isfinite(valid)]
        if len(finite) >= 5:                     # winsorise 5/95 in larger groups
            lo, hi = finite.quantile(0.05), finite.quantile(0.95)
            valid = valid.where(~np.isfinite(valid), valid.clip(lo, hi))
        v = sign * valid
        if len(v) == 1:
            r = pd.Series(50.0, index=v.index)
        else:
            r = (v.rank(method="average") - 1) / (len(v) - 1) * 100
        return r.reindex(s.index)
    return x.groupby(df["sector_key"], group_keys=False).apply(rank_group)


def score_universe(mt, weights=None):
    weights = weights or WEIGHTS
    out = mt[["name", "sector", "sector_key", "market_cap", "price",
              "n_analysts", "vol_1y"]].copy()
    pct = pd.DataFrame(index=mt.index)
    for factor, metrics in FACTORS.items():
        cols = []
        for m, sign in metrics.items():
            pct[m] = sector_percentile(mt, m, sign)
            cols.append(m)
        present = pct[cols].notna().sum(axis=1)
        raw = pct[cols].mean(axis=1, skipna=True)
        raw[present < max(1, math.ceil(MIN_METRIC_SHARE * len(cols)))] = np.nan
        out[f"{factor}_raw"] = raw
        # Grade = percentile of the factor score within the sector.
        tmp = pd.DataFrame({f"__{factor}": raw, "sector_key": mt["sector_key"]})
        out[factor] = sector_percentile(tmp, f"__{factor}", +1)
        out[f"{factor}_grade"] = out[factor].map(to_grade)

    # Composite on a 0-100 scale; missing factors take the sector median (50).
    comp = sum(out[f].fillna(50) * w for f, w in weights.items()) / sum(weights.values())
    vol_pct = mt["vol_1y"].groupby(mt["sector_key"]).rank(pct=True).fillna(0.5)
    size_pct = np.log10(mt["market_cap"].where(mt["market_cap"] > 0)).rank(pct=True).fillna(0.5)
    comp = comp - RISK_PENALTY * vol_pct + SIZE_TILT * size_pct
    out["composite"] = comp

    z = (comp - comp.mean()) / (comp.std(ddof=0) or 1.0)
    score = (3 + SCORE_SLOPE * z).clip(1.0, 5.0)

    capped, reasons = [], []
    for tk in out.index:
        why = [f"{f} {out.at[tk, f + '_grade']}" for f, worst in CAP_RULES.items()
               if out.at[tk, f + "_grade"] != "NA"
               and grade_rank(out.at[tk, f + "_grade"]) <= grade_rank(worst)]
        reasons.append(", ".join(why))
        capped.append(bool(why) and score[tk] > HOLD_CAP)
    out["cap_reason"] = reasons
    out["capped"] = capped
    score = score.where(~out["capped"], HOLD_CAP)

    eligible = (mt["n_analysts"].fillna(0) >= 1) & (mt["quote_type"].isin(["EQUITY", ""]))
    out["eligible"] = eligible
    out["quant_score"] = score.round(2).where(eligible)
    out["quant_rating"] = out["quant_score"].map(to_rating)
    return out, pct


# ----------------------------------------------------------------------------
# Comparison with Seeking Alpha
# ----------------------------------------------------------------------------
LABEL_NUM = {"Strong Sell": 1, "Sell": 2, "Hold": 3, "Buy": 4, "Strong Buy": 5}


def compare_with_sa(res, sa_csv):
    sa = pd.read_csv(sa_csv)
    sa["ticker"] = sa["ticker"].str.upper().str.strip()
    sa = sa.set_index("ticker")
    rows = []
    for tk in sa.index:
        if tk not in res.index:
            continue
        r = {"ticker": tk, "sa_rating": sa.at[tk, "sa_rating"],
             "sa_score": fnum(sa.at[tk, "sa_score"]) if "sa_score" in sa else float("nan"),
             "our_rating": res.at[tk, "quant_rating"], "our_score": res.at[tk, "quant_score"]}
        for f in FACTORS:
            col = f"sa_{f}"
            r[col] = sa.at[tk, col] if col in sa.columns else ""
            r[f"our_{f}"] = res.at[tk, f + "_grade"]
        rows.append(r)
    cmp_ = pd.DataFrame(rows).set_index("ticker") if rows else pd.DataFrame()
    if cmp_.empty:
        return cmp_, {}
    a = cmp_["sa_rating"].map(LABEL_NUM)
    b = cmp_["our_rating"].map(LABEL_NUM)
    stats = {
        "n": int(len(cmp_)),
        "exact_match": float((a == b).mean()),
        "within_one_notch": float(((a - b).abs() <= 1).mean()),
        "rating_spearman": float(a.corr(b, method="spearman")) if len(cmp_) > 2 else float("nan"),
    }
    if cmp_["sa_score"].notna().sum() > 2:
        stats["score_mae"] = float((cmp_["sa_score"] - cmp_["our_score"]).abs().mean())
        stats["score_spearman"] = float(cmp_["sa_score"].corr(cmp_["our_score"], method="spearman"))
    grade_hits = []
    for f in FACTORS:
        s = cmp_[f"sa_{f}"].astype(str)
        o = cmp_[f"our_{f}"].astype(str)
        mask = s.isin(GRADE_ORDER) & o.isin(GRADE_ORDER)
        if mask.any():
            diff = (s[mask].map(grade_rank) - o[mask].map(grade_rank)).abs()
            stats[f"{f}_grade_within_2_steps"] = float((diff <= 2).mean())
            stats[f"{f}_grade_mean_abs_steps"] = float(diff.mean())
    return cmp_, stats


# ----------------------------------------------------------------------------
# HTML report
# ----------------------------------------------------------------------------
RATING_COLOR = {"Strong Buy": "#0b6e4f", "Buy": "#4f9d74", "Hold": "#c9971a",
                "Sell": "#d9682b", "Strong Sell": "#b3261e", "Not Rated": "#888"}


def grade_color(g):
    if g == "NA":
        return "#bbb"
    r = grade_rank(g) / (len(GRADE_ORDER) - 1)
    return f"hsl({int(r * 130)},55%,42%)"


def fmt(v, kind="pct"):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, float) and math.isinf(v):
        return "neg"
    if kind == "pct":
        return f"{v * 100:.1f}%"
    if kind == "x":
        return f"{v:.1f}x"
    return f"{v:,.2f}"


METRIC_KIND = {m: ("x" if f == "value" else "pct") for f, ms in FACTORS.items() for m in ms}
METRIC_KIND["eps_up_down_30d"] = "num"


def write_html(res, mt, pct, path, targets, cmp_=None, stats=None, source=""):
    e = html.escape
    def chip(g):
        return f'<span class="g" style="background:{grade_color(g)}">{e(g)}</span>'
    rows = []
    for tk in targets:
        if tk not in res.index:
            continue
        r = res.loc[tk]
        rows.append(
            f"<tr><td><b>{e(tk)}</b><br><small>{e(str(r['name']))}</small></td>"
            f"<td>{e(str(r['sector']))}</td>"
            f"<td><span class='r' style='background:{RATING_COLOR[r['quant_rating']]}'>"
            f"{e(r['quant_rating'])}</span></td><td>{fmt(r['quant_score'], 'num')}</td>"
            + "".join(f"<td>{chip(r[f + '_grade'])}</td>" for f in FACTORS)
            + f"<td><small>{e(r['cap_reason']) if r['capped'] else ''}</small></td></tr>")
    details = []
    for tk in targets:
        if tk not in res.index:
            continue
        blocks = []
        for f, ms in FACTORS.items():
            lines = "".join(
                f"<tr><td>{e(m)}</td><td>{fmt(mt.at[tk, m], METRIC_KIND[m])}</td>"
                f"<td>{fmt(pct.at[tk, m] / 100 if not math.isnan(pct.at[tk, m]) else float('nan'))}</td></tr>"
                for m in ms)
            blocks.append(f"<div class='card'><h4>{f.title()} {chip(res.at[tk, f + '_grade'])}</h4>"
                          f"<table class='m'><tr><th>metric</th><th>value</th><th>sector pct</th></tr>"
                          f"{lines}</table></div>")
        n_peers = int((res["sector_key"] == res.at[tk, "sector_key"]).sum())
        details.append(f"<h3>{e(tk)} – {e(str(res.at[tk, 'name']))} "
                       f"<small>({n_peers} stocks in sector group)</small></h3>"
                       f"<div class='grid'>{''.join(blocks)}</div>")
    cmp_html = ""
    if cmp_ is not None and not cmp_.empty:
        crow = "".join(
            f"<tr><td><b>{e(tk)}</b></td><td>{e(str(c['sa_rating']))}</td><td>{fmt(c['sa_score'], 'num')}</td>"
            f"<td>{e(str(c['our_rating']))}</td><td>{fmt(c['our_score'], 'num')}</td>"
            + "".join(f"<td>{e(str(c['sa_' + f]))} / {e(str(c['our_' + f]))}</td>" for f in FACTORS)
            + "</tr>" for tk, c in cmp_.iterrows())
        st = "".join(f"<li>{e(k)}: <b>{v:.2f}</b></li>" if isinstance(v, float) else
                     f"<li>{e(k)}: <b>{v}</b></li>" for k, v in (stats or {}).items())
        cmp_html = (f"<h2>Comparison with Seeking Alpha</h2><ul>{st}</ul>"
                    f"<table><tr><th>Ticker</th><th>SA rating</th><th>SA score</th><th>Our rating</th>"
                    f"<th>Our score</th>" + "".join(f"<th>{f.title()}<br><small>SA / ours</small></th>"
                                                    for f in FACTORS) + f"</tr>{crow}</table>")
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Quant Ratings</title>
<style>body{{font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;max-width:1150px;margin:auto;padding:20px;color:#1c2430}}
table{{border-collapse:collapse;width:100%;margin:10px 0}}th,td{{border:1px solid #dde3ea;padding:6px 8px;text-align:left}}
th{{background:#f4f6f8}}.g,.r{{color:#fff;border-radius:6px;padding:2px 8px;font-weight:600;font-size:12px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px}}
.card{{border:1px solid #dde3ea;border-radius:8px;padding:8px;background:#fafbfc}}.card h4{{margin:2px 0 6px}}
table.m td,table.m th{{font-size:12px;padding:3px 5px}}h2{{border-bottom:2px solid #0b6e4f;padding-bottom:4px}}</style></head>
<body><h1>Quant Ratings</h1><p>Generated {datetime.now():%Y-%m-%d %H:%M} · data: {e(source)} ·
universe: {len(res)} stocks in {res['sector_key'].nunique()} sectors. Educational model, not investment advice.</p>
<h2>Ratings</h2><table><tr><th>Ticker</th><th>Sector</th><th>Rating</th><th>Score</th>
{''.join(f'<th>{f.title()}</th>' for f in FACTORS)}<th>Capped by</th></tr>{''.join(rows)}</table>
{cmp_html}<h2>Factor details</h2>{''.join(details)}</body></html>"""
    with open(path, "w") as f:
        f.write(doc)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def gather(targets, n_peers, offline, snapshot, no_cache):
    if offline:
        return synthetic_universe(targets), "synthetic (offline)"
    if snapshot:
        with open(snapshot) as f:
            snap = json.load(f)
        missing = [t for t in targets if t not in snap]
        if missing:
            log(f"Warning: not in snapshot: {', '.join(missing)}")
        return snap, f"snapshot {os.path.basename(snapshot)}"
    log(f"Fetching {len(targets)} target(s) + {BENCHMARK} ...")
    raw = load_raw(targets + [BENCHMARK], use_cache=not no_cache)
    sectors = sorted({(raw[t]["info"] or {}).get("sectorKey") for t in targets
                      if t in raw and (raw[t]["info"] or {}).get("sectorKey")})
    peers = []
    for s in sectors:
        ps = sector_peers(s, n_peers)
        log(f"Sector {s}: {len(ps)} peers")
        peers += [p for p in ps if p not in raw and p not in peers]
    if peers:
        log(f"Fetching {len(peers)} peer(s) ...")
        raw.update(load_raw(peers, use_cache=not no_cache))
    # Keep only peers that really are in a target sector.
    keep = {t for t in raw if t == BENCHMARK or t in targets
            or (raw[t].get("info") or {}).get("sectorKey") in sectors}
    return {k: v for k, v in raw.items() if k in keep}, "Yahoo Finance via yfinance"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Seeking Alpha-style quant rating with yfinance")
    ap.add_argument("tickers", nargs="*", help="one or more tickers, e.g. AAPL MSFT")
    ap.add_argument("--tickers", dest="tickers_opt", nargs="+", default=[])
    ap.add_argument("--peers", type=int, default=20, help="sector peers per sector (default 20)")
    ap.add_argument("--offline", action="store_true", help="synthetic data, no network")
    ap.add_argument("--snapshot", help="read raw data from a snapshot JSON instead of Yahoo")
    ap.add_argument("--save-snapshot", help="write the raw data to a snapshot JSON")
    ap.add_argument("--compare", help="CSV of Seeking Alpha ratings to compare against")
    ap.add_argument("--no-cache", action="store_true", help="ignore today's download cache")
    ap.add_argument("--out", default=OUT_DIR, help="output directory")
    args = ap.parse_args(argv)

    targets = [t.upper().replace(".", "-") for t in (args.tickers + args.tickers_opt)]
    if not targets:
        targets = ["AAPL", "MSFT", "NVDA", "JPM", "XOM", "KO"] if args.offline else []
    if not targets:
        ap.error("give at least one ticker (or use --offline)")
    os.makedirs(args.out, exist_ok=True)

    raw, source = gather(targets, args.peers, args.offline, args.snapshot, args.no_cache)
    if args.save_snapshot:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_snapshot)), exist_ok=True)
        with open(args.save_snapshot, "w") as f:
            json.dump(raw, f)
        log(f"Snapshot written: {args.save_snapshot}")

    mt = build_metric_table(raw)
    res, pct = score_universe(mt)
    targets = [t for t in targets if t in res.index]

    cols = ["sector", "quant_rating", "quant_score"] + [f + "_grade" for f in FACTORS] + ["cap_reason"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res.loc[targets, cols].to_string())
    res.to_csv(os.path.join(args.out, "quant_ratings_universe.csv"))
    res.loc[targets].to_csv(os.path.join(args.out, "quant_ratings.csv"))
    mt.to_csv(os.path.join(args.out, "quant_metrics_universe.csv"))

    cmp_, stats = (None, None)
    if args.compare:
        cmp_, stats = compare_with_sa(res, args.compare)
        if cmp_ is not None and not cmp_.empty:
            print("\nComparison with Seeking Alpha:")
            print(cmp_[["sa_rating", "sa_score", "our_rating", "our_score"]].to_string())
            print(json.dumps(stats, indent=2))
            cmp_.to_csv(os.path.join(args.out, "sa_comparison.csv"))
    report = os.path.join(args.out, "quant_rating_report.html")
    write_html(res, mt, pct, report, targets, cmp_, stats, source)
    print(f"\nReport: {report}")
    return res


if __name__ == "__main__":
    main()

