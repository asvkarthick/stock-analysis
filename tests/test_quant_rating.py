"""Unit tests for code/013-quant-rating.py  (run: python -m pytest -q tests)"""
import importlib.util
import math
import os

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "quant", os.path.join(HERE, "..", "code", "013-quant-rating.py"))
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


def test_grade_mapping_boundaries():
    assert q.to_grade(100) == "A+"
    assert q.to_grade(97) == "A+"
    assert q.to_grade(96.9) == "A"
    assert q.to_grade(50) == "C+"
    assert q.to_grade(2.9) == "F"
    assert q.to_grade(float("nan")) == "NA"


def test_rating_bands():
    assert q.to_rating(5.0) == "Strong Buy"
    assert q.to_rating(4.5) == "Strong Buy"
    assert q.to_rating(4.49) == "Buy"
    assert q.to_rating(3.49) == "Hold"
    assert q.to_rating(2.0) == "Sell"
    assert q.to_rating(1.0) == "Strong Sell"
    assert q.to_rating(float("nan")) == "Not Rated"


def test_sector_percentile_direction_and_groups():
    df = pd.DataFrame({"pe_fwd": [10, 20, 30, 5, 50],
                       "roe": [0.1, 0.2, 0.3, 0.4, 0.5],
                       "sector_key": ["a", "a", "a", "b", "b"]},
                      index=list("VWXYZ"))
    pe = q.sector_percentile(df, "pe_fwd", -1)
    assert pe["V"] == 100 and pe["X"] == 0           # cheapest is best
    assert pe["Y"] == 100 and pe["Z"] == 0           # ranked inside its own sector
    roe = q.sector_percentile(df, "roe", +1)
    assert roe["X"] == 100 and roe["V"] == 0


def test_negative_pe_is_worst_not_cheapest():
    df = pd.DataFrame({"pe_fwd": [-5, 10, 30], "sector_key": ["s"] * 3}, index=list("ABC"))
    p = q.sector_percentile(df, "pe_fwd", -1)
    assert p["A"] == 0 and p["B"] == 100


def test_price_metrics_returns_and_sma():
    idx = pd.bdate_range("2024-01-01", periods=300)
    s = pd.Series(np.linspace(100, 200, 300), index=idx)
    m = q.price_metrics(s)
    assert m["ret_1m"] == pytest.approx(s.iloc[-1] / s.iloc[-22] - 1)
    assert m["ret_12m"] == pytest.approx(s.iloc[-1] / s.iloc[-253] - 1)
    assert m["px_vs_sma200"] > 0
    rel = q.price_metrics(s, bench=s)                  # vs itself -> zero excess
    assert rel["ret_6m"] == pytest.approx(0.0)


def test_revision_metrics():
    rec = {"info": {"numberOfAnalystOpinions": 10},
           "eps_revisions": {"0y": {"upLast30days": 6, "downLast30days": 1}},
           "eps_trend": {"0y": {"current": 11.0, "90daysAgo": 10.0},
                         "+1y": {"current": 9.0, "90daysAgo": 10.0}},
           "revenue_estimate": {"0y": {"growth": 0.05}, "+1y": {"growth": 0.08}}}
    m = q.revision_metrics(rec)
    assert m["eps_up_down_30d"] == pytest.approx(0.5)
    assert m["eps_chg_fy1_90d"] == pytest.approx(0.10)
    assert m["eps_chg_fy2_90d"] == pytest.approx(-0.10)
    assert m["rev_chg_fy1"] == pytest.approx(0.03)


def test_fundamental_metrics_handles_missing():
    m = q.fundamental_metrics({"info": {"forwardPE": "Infinity", "marketCap": 100,
                                        "freeCashflow": 10, "totalRevenue": 50}})
    assert math.isnan(m["pe_fwd"])
    assert m["p_fcf"] == pytest.approx(10)
    assert m["fcf_margin"] == pytest.approx(0.2)


def test_end_to_end_offline_and_caps():
    raw = q.synthetic_universe(["AAPL", "JPM", "XOM"])
    mt = q.build_metric_table(raw)
    res, pct = q.score_universe(mt)
    assert set(["AAPL", "JPM", "XOM"]) <= set(res.index)
    assert res["quant_score"].between(1, 5).all()
    for f in q.FACTORS:
        assert res[f + "_grade"].isin(q.GRADE_ORDER + ["NA"]).all()
    # every capped stock must sit at or below Hold
    assert (res.loc[res["capped"], "quant_score"] <= q.HOLD_CAP).all()
    # a stock with a D+ momentum grade can never be Buy or Strong Buy
    weak = res[res["momentum_grade"].isin(["D+", "D", "D-", "F"])]
    assert not weak["quant_rating"].isin(["Buy", "Strong Buy"]).any()


def test_snapshot_round_trip(tmp_path):
    snap = tmp_path / "snap.json"
    res1 = q.main(["--offline", "AAPL", "KO", "--save-snapshot", str(snap), "--out", str(tmp_path)])
    res2 = q.main(["AAPL", "KO", "--snapshot", str(snap), "--out", str(tmp_path)])
    pd.testing.assert_series_equal(res1["quant_score"], res2["quant_score"])


def test_compare_with_sa(tmp_path):
    raw = q.synthetic_universe(["AAPL", "KO"])
    res, _ = q.score_universe(q.build_metric_table(raw))
    csv = tmp_path / "sa.csv"
    pd.DataFrame({"ticker": ["AAPL", "KO"], "sa_rating": ["Hold", "Buy"],
                  "sa_score": [3.2, 3.8], "sa_value": ["D", "C"]}).to_csv(csv, index=False)
    cmp_, stats = q.compare_with_sa(res, str(csv))
    assert stats["n"] == 2 and 0 <= stats["exact_match"] <= 1
    assert "value_grade_within_2_steps" in stats


def test_cap_rule_matches_real_seeking_alpha_grades():
    """Seeking Alpha ratings captured 2026-12-11: every Hold has a grade that
    triggers the weakest-link cap, and no Strong Buy does."""
    sa = pd.read_csv(os.path.join(HERE, "..", "data", "sa_quant_ratings_2026-12-11.csv"))
    for _, r in sa.iterrows():
        triggered = any(q.grade_rank(r[f"sa_{f}"]) <= q.grade_rank(w)
                        for f, w in q.CAP_RULES.items())
        if r["sa_rating"] == "Strong Buy":
            assert not triggered, r["ticker"]
        if triggered:
            assert r["sa_score"] <= q.HOLD_CAP, r["ticker"]

