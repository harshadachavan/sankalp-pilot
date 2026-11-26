"""nodes_tracking.py - the TRACKING branch (Final Agent Design, "Tracking branch").

Chain: load_register -> age_days -> verification_age -> shared finish.

Tracking reads the claims register only and SHOWS lateness. It never blocks a claim and never deducts a fee.
It serves Neha's team, Kavita and the CFO's monthly view. Every figure carries the file it comes from.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from . import config as C
from .data import ev, get_data
from .state import SankalpState

SRC = "expiry_claims.csv"


def load_register(state: SankalpState) -> Dict[str, Any]:
    """Load the claims register (already de-duplicated: 23 repeated rows were removed in cleaning). Optional filters from the screen."""
    d = get_data()
    df = d.claims.copy()
    p = state.get("params") or {}
    for key in ("cnf_code", "stockist_code"):
        if p.get(key):
            df = df[df[key] == str(p[key]).upper()]
    return {"tracking_rows": df, "retries": 0, "line_results": [], "lines": [],
            "decision_log": ["load_register: %d claims loaded from %s" % (len(df), SRC)]}


def age_days(state: SankalpState) -> Dict[str, Any]:
    """R16 - age of each credit note: claim_date to credit_note_date (or to today if pending). Over 30 days = Late.
    Late is SHOWN for information; it is never a flag on a claim. Also notes partial credits (Neha ruling)."""
    df = state["tracking_rows"].copy()
    end = df["credit_note_date"].fillna(pd.Timestamp(C.AS_OF_DATE))
    df["age_days"] = (end - df["claim_date"]).dt.days
    df["late"] = df["age_days"] > C.CREDIT_NOTE_DAYS
    df["partial_credit"] = (df["status"].str.lower() == "credited") & (df["credit_value_inr"] < df["claim_value_inr"] - 0.005)
    cred = df[df["status"].str.lower() == "credited"]
    summ = {
        "claims_in_register": int(len(df)),
        "credited_claims": int(len(cred)),
        "credited_late_over_30d": int(cred["late"].sum()),
        "late_pct": round(100.0 * cred["late"].mean(), 2) if len(cred) else 0.0,
        "median_days_to_credit": float(cred["age_days"].median()) if len(cred) else None,
        "partial_credits": int(df["partial_credit"].sum()),
        "partial_credit_gap_inr": round(float((df.loc[df["partial_credit"], "claim_value_inr"] - df.loc[df["partial_credit"], "credit_value_inr"]).sum()), 2),
        "pending_claims": int((df["status"].str.lower() == "pending").sum()),
    }
    by_cnf = (cred.groupby("cnf_code").agg(credited=("claim_no", "count"), late=("late", "sum"))
              .assign(late_pct=lambda x: (100 * x["late"] / x["credited"]).round(1)).reset_index())
    return {"tracking_rows": df, "summary": summ, "tables": {"late_by_cnf": by_cnf.to_dict("records")},
            "decision_log": ["age_days: %d of %d credited claims took more than %d days (%.1f%%)" % (
                summ["credited_late_over_30d"], summ["credited_claims"], C.CREDIT_NOTE_DAYS, summ["late_pct"])]}


def verification_age(state: SankalpState) -> Dict[str, Any]:
    """R15 / R22 - open claims and the C&F target. The register has NO verification date and no holiday calendar is given (Q9),
    so we show weekdays open for pending claims, label the data gap, and show the C&F 95% target for information only."""
    df = state["tracking_rows"]
    summ = dict(state["summary"])
    pend = df[df["status"].str.lower() == "pending"].copy()
    asof = np.datetime64(C.AS_OF_DATE)
    pend["weekdays_open"] = [int(np.busday_count(cd.date(), asof)) for cd in pend["claim_date"]]
    summ["pending_over_10_weekdays"] = int((pend["weekdays_open"] > C.VERIFY_WORKING_DAYS).sum())
    summ["data_gap"] = ("The register has no verification date and no holiday calendar is given (Q9): the 10-working-day rule and the %d%% "
                        "C&F target cannot be computed exactly. Weekdays open are shown instead." % round(C.CNF_VERIFY_TARGET * 100))
    # claims grouped by stockist (the monthly report for the CFO, action A2)
    cred = df[df["status"].str.lower() == "credited"]
    by_stk = (cred.groupby("stockist_code").agg(credited=("claim_no", "count"), late=("late", "sum"), credited_inr=("credit_value_inr", "sum"))
              .reset_index().sort_values("late", ascending=False))
    by_month = (df.assign(month=df["claim_date"].dt.strftime("%Y-%m")).groupby("month").agg(claims=("claim_no", "count"), late=("late", "sum")).reset_index())
    items: List[Dict[str, Any]] = [{
        "id": "track-overall", "kind": "tracking", "decision": "info",
        "reason": "%.1f%% of credited claims got their credit note after more than %d days. Late is shown for information only and never blocks a claim." % (
            summ["late_pct"], C.CREDIT_NOTE_DAYS),
        "facts": ["credited claims: %d" % summ["credited_claims"], "over %d days: %d (%.1f%%)" % (C.CREDIT_NOTE_DAYS, summ["credited_late_over_30d"], summ["late_pct"]),
                  "median days to credit: %g" % summ["median_days_to_credit"], "pending claims: %d" % summ["pending_claims"]],
        "evidence": [ev("credited claims", summ["credited_claims"], SRC), ev("credited over %d days" % C.CREDIT_NOTE_DAYS, summ["credited_late_over_30d"], SRC),
                     ev("late percent", summ["late_pct"], SRC)]}]
    for r in state["tables"]["late_by_cnf"]:
        items.append({"id": "track-%s" % r["cnf_code"], "kind": "tracking", "decision": "info",
                      "reason": "Late credit notes at %s." % r["cnf_code"],
                      "facts": ["credited: %d" % r["credited"], "late: %d" % r["late"], "late percent: %g" % r["late_pct"]],
                      "evidence": [ev("credited", r["credited"], SRC), ev("late", r["late"], SRC), ev("late percent", r["late_pct"], SRC)]})
    pend_top = pend.sort_values("weekdays_open", ascending=False).head(C.TOP_N_ROWS_SHOWN)
    tables = dict(state["tables"])
    tables["claims_by_stockist"] = by_stk.head(C.TOP_N_ROWS_SHOWN).to_dict("records")
    tables["claims_by_month"] = by_month.to_dict("records")
    tables["oldest_pending"] = [{"claim_no": r.claim_no, "stockist_code": r.stockist_code, "claim_date": str(r.claim_date)[:10],
                                 "weekdays_open": int(r.weekdays_open), "source": "%s row %d" % (SRC, int(r.source_row))} for r in pend_top.itertuples()]
    return {"summary": summ, "tables": tables, "items": items,
            "decision_log": ["verification_age: %d pending claims, %d over %d weekdays; data gap labelled" % (
                summ["pending_claims"], summ["pending_over_10_weekdays"], C.VERIFY_WORKING_DAYS)]}
