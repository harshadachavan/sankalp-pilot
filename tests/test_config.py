"""test_config.py - every policy number is in config.py with the value the Final Agent Design table gives (and nowhere else)."""
from datetime import date

from sankalp import config as C


def test_policy_numbers_match_the_design_table():
    assert (C.NE_WINDOW_DAYS, C.EXPIRED_WINDOW_DAYS, C.OLD_EXPIRED_WINDOW_DAYS) == (90, 90, 180)
    assert C.OLD_LIMIT_UNTIL == date(2024, 4, 1) and C.NO_INVOICE_ROUTE_FROM == date(2025, 4, 1)
    assert (C.TRANSIT_CLAIM_DAYS, C.CREDIT_NOTE_DAYS, C.VERIFY_WORKING_DAYS, C.CNF_VERIFY_TARGET) == (7, 30, 10, 0.95)
    assert (C.MIN_RSL, C.BLOCK_DAYS, C.EARLY_WARNING_RSL) == (0.60, 60, 0.70)
    assert (C.EXCESS_COVER_MONTHS, C.TOP_UP_MONTHS, C.MAX_SHIPMENT_MONTHS) == (2.0, 2, 1.2)
    assert (C.CDC_RETURN_TRANSIT_DAYS, C.CDC_RETURN_MIN_VALUE_INR, C.SHARE_SMOOTHING_MONTHS) == (14, 500000, 6)
    assert (C.SCHEME_MIN_ORDER_MULTIPLE, C.SCHEME_LOOKBACK_MONTHS, C.STOCKIST_STOCK_CAP_MONTHS, C.FREE_GOODS_CAP) == (1.5, 3, 2.5, 0.03)
    assert C.DAYS_PER_MONTH == 30.4 and C.MAX_EXPLANATION_RETRIES == 1


def test_top_n_explained_is_set_and_logged():
    assert isinstance(C.TOP_N_EXPLAINED, int) and C.TOP_N_EXPLAINED > 0          # the number is an assumption: see docs/decision_log.md


def test_four_tasks_and_owners():
    assert C.TASKS == ("claim", "track", "stock", "scheme")
    assert all(t in C.OWNERS for t in C.TASKS)


def test_client_facts_and_dates_live_in_config():
    assert C.PRICE_DROP_DAYS == 30 and C.HOOGHLY_CNF == "CF-E01"
    assert (C.ALLOCATION_BASE_FROM, C.ALLOCATION_BASE_TO) == (date(2024, 4, 1), date(2025, 3, 31))
    assert C.MONTHLY_SNAPSHOTS_FROM == date(2026, 4, 30)


def test_stock_window_follows_its_own_setting(monkeypatch):
    """The stock branch must read DISPATCH_LOOKBACK_MONTHS (it used to read the scheme setting by mistake)."""
    import pandas as pd
    from sankalp import nodes_stock
    monkeypatch.setattr(C, "DISPATCH_LOOKBACK_MONTHS", 6)
    monkeypatch.setattr(C, "SCHEME_LOOKBACK_MONTHS", 3)
    assert nodes_stock._window_start() == pd.Timestamp("2026-04-01")


def test_model_name_reads_the_deploy_guide_variable_too(monkeypatch):
    """The deploy guide sets MODEL on Vercel; SANKALP_MODEL still wins when both are set."""
    import importlib
    monkeypatch.delenv("SANKALP_MODEL", raising=False)
    monkeypatch.setenv("MODEL", "some/model-a")
    assert importlib.reload(C).MODEL_NAME == "some/model-a"
    monkeypatch.setenv("SANKALP_MODEL", "some/model-b")
    assert importlib.reload(C).MODEL_NAME == "some/model-b"
    monkeypatch.undo()
    importlib.reload(C)                                                       # leave config as the other tests expect


def test_three_model_calls_fit_inside_the_vercel_time_limit():
    import json
    from pathlib import Path
    vercel = json.loads((Path(__file__).resolve().parent.parent / "vercel.json").read_text())
    assert C.MAX_MODEL_CALLS * C.MODEL_TIMEOUT_SECONDS < vercel["functions"]["api/index.py"]["maxDuration"] <= 300   # 300 s = Hobby ceiling
