"""nodes_scheme.py - the SCHEME branch (Final Agent Design, "Scheme branch").

Chain: load_scheme_lines -> minimum_order -> scheme_checks -> shared finish.

Scheme checks ALWAYS WARN and never block an order. They serve the RSMs and Arjun before each scheme list.
K2 identifies a scheme line by its scheme_code; K3 minimum order (paid packs only); K5 stockist cover (an ESTIMATE, because
secondary sales are not visible); K6 the 3% free-goods cap across the whole portfolio each quarter (CFO co-sign if above).
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from . import config as C
from . import rules as R
from .data import ev, get_data
from .state import SankalpState

SALES = "primary_sales.csv"


def load_scheme_lines(state: SankalpState) -> Dict[str, Any]:
    """K2 - a line is a scheme line if it carries a scheme_code. Default view: the current quarter. Filters from the screen
    (stockist, SKU, invoice) look at ANY date. A scheme line dated outside the 22nd-to-month-end window is noted, not rejected."""
    d = get_data()
    p = state.get("params") or {}
    s = d.sales[d.sales["scheme_code"].notna()].copy()
    filt = {k: str(v).upper() for k, v in p.items() if k in ("stockist_code", "sku_code", "invoice_no") and v}
    for k, v in filt.items():
        s = s[s[k] == v]
    if not filt:
        s = s[s["invoice_date"] >= pd.Timestamp(C.AS_OF_DATE).to_period("Q").start_time]     # first day of the current quarter
    return {"scheme_lines": s, "items": [], "retries": 0, "line_results": [], "lines": [],
            "decision_log": ["load_scheme_lines: %d scheme-coded rows loaded (%s)" % (len(s), "filtered" if filt else "current quarter")]}


def _window(inv_date: pd.Timestamp):
    """The scheme window for a date: the 22nd to month-end in a quarter's last month (Annex B), else the calendar month."""
    start = inv_date.replace(day=C.SCHEME_WINDOW_FROM_DAY) if inv_date.month in (3, 6, 9, 12) else inv_date.replace(day=1)
    return start, inv_date + pd.offsets.MonthEnd(0)


def minimum_order(state: SankalpState) -> Dict[str, Any]:
    """K3 - paid packs >= 1.5 x the stockist's average monthly PAID purchases of that SKU over the 3 prior NON-scheme months
    (free packs excluded). Below the minimum: flag. If the single invoice is below it but the whole scheme window is above it,
    which count applies is not defined: needs a person. K5 (estimate) is worked out here too."""
    d = get_data()
    lines = state["scheme_lines"]
    sales = d.sales
    sales_m = sales.assign(month=sales["invoice_date"].dt.to_period("M"))
    paid_m = sales_m.groupby(["stockist_code", "sku_code", "month"])["invoiced_qty"].sum()
    scheme_m = sales_m.groupby(["stockist_code", "sku_code", "month"])["is_scheme_line"].any()
    inv = (lines.groupby(["invoice_no", "stockist_code", "cnf_code", "sku_code", "scheme_code", "invoice_date"])
           .agg(paid=("invoiced_qty", "sum"), free=("free_qty", "sum"), value=("net_value_inr", "sum"), row=("source_row", "first")).reset_index())
    # vectorised: join every scheme invoice to that stockist+SKU's invoice history ONCE, then filter by date (a python loop here took 20 s)
    w = inv["invoice_date"].map(_window)
    inv["w0"], inv["w1"] = [x[0] for x in w], [x[1] for x in w]
    hist = sales[["stockist_code", "sku_code", "invoice_date", "invoiced_qty", "free_qty"]].rename(columns={"invoice_date": "d", "invoiced_qty": "pq", "free_qty": "fq"})
    j = inv[["invoice_no", "stockist_code", "sku_code", "invoice_date", "w0", "w1"]].merge(hist, on=["stockist_code", "sku_code"])
    win_paid = j[(j["d"] >= j["w0"]) & (j["d"] <= j["w1"])].groupby("invoice_no")["pq"].sum()
    rec = j[(j["d"] > j["invoice_date"] - pd.DateOffset(months=3)) & (j["d"] <= j["invoice_date"])].groupby("invoice_no").agg(p=("pq", "sum"), f=("fq", "sum"))
    results: List[Dict[str, Any]] = []
    for r in inv.itertuples():
        stk, sku = r.stockist_code, r.sku_code
        month = r.invoice_date.to_period("M")
        prior_months = [month - i for i in range(1, 8)]                  # look back until 3 non-scheme months are found
        usable = [m for m in prior_months if (stk, sku, m) in paid_m.index and not bool(scheme_m.get((stk, sku, m), False))][:C.SCHEME_LOOKBACK_MONTHS]
        avg = float(np.mean([paid_m[(stk, sku, m)] for m in usable])) if usable else 0.0
        window_paid = float(win_paid.get(r.invoice_no, 0.0))
        chk = R.scheme_minimum_check(float(r.paid), window_paid, avg)
        # K5 estimate: packs bought in the 3 months to this invoice (paid + free) beyond 3 months of normal buying, in months of normal buying
        bought = float(rec["p"].get(r.invoice_no, 0.0) + rec["f"].get(r.invoice_no, 0.0))
        est_cover = None if avg <= 0 else round(max(0.0, bought - C.SCHEME_LOOKBACK_MONTHS * avg) / avg, 2)
        results.append({"invoice_no": r.invoice_no, "stockist_code": stk, "cnf_code": r.cnf_code, "sku_code": sku, "scheme_code": r.scheme_code, "invoice_date": str(r.invoice_date)[:10],
                        "paid": float(r.paid), "free": float(r.free), "avg_monthly_paid": round(avg, 1), "minimum": chk["minimum"], "window_paid": window_paid,
                        "k3": chk["status"], "est_cover_months": est_cover, "in_window": R.scheme_window_ok(r.invoice_date), "value_inr": float(r.value),
                        "source": "%s row %d" % (SALES, int(r.row))})
    return {"scheme_flags": results, "decision_log": ["minimum_order: %d scheme invoice lines tested against the %.1fx minimum (paid packs only)" % (len(results), C.SCHEME_MIN_ORDER_MULTIPLE)]}


def scheme_checks(state: SankalpState) -> Dict[str, Any]:
    """K2 note, K3 result, K5 warning and K6 portfolio cap -> items for the shared finish. Nothing here ever blocks an order."""
    d = get_data()
    flags = state["scheme_flags"]
    items: List[Dict[str, Any]] = []
    for f in flags:
        notes = []
        decision = "ok"
        if f["k3"] == "unclear":
            decision = "needs_person"
            notes.append("K3: this invoice paid %g is below the minimum %g, but the whole scheme window paid %g is above it. The policy does not say which count applies" % (f["paid"], f["minimum"], f["window_paid"]))
        elif f["k3"] == "below":
            decision = "flag_below_minimum"
            notes.append("K3: paid %g is below the minimum %g (%g x average monthly paid %g)" % (f["paid"], f["minimum"], C.SCHEME_MIN_ORDER_MULTIPLE, f["avg_monthly_paid"]))
        elif f["k3"] == "no_history":
            notes.append("K3: no earlier non-scheme purchases to average, so the minimum cannot be worked out")
        if f["est_cover_months"] is None or f["est_cover_months"] > C.STOCKIST_STOCK_CAP_MONTHS:
            notes.append("K5 (estimate): stockist cover %s is above or cannot be compared with the %.1f-month cap: warn the RSM and Arjun" %
                         ("unknown" if f["est_cover_months"] is None else "%.2f months" % f["est_cover_months"], C.STOCKIST_STOCK_CAP_MONTHS))
            if decision == "ok":
                decision = "warn_stockist_stock"
        else:
            notes.append("K5 (estimate): %.2f months, within the %.1f-month cap. Secondary sales are not visible, so this is an estimate" % (f["est_cover_months"], C.STOCKIST_STOCK_CAP_MONTHS))
        if not f["in_window"]:
            notes.append("K2: dated outside the day-%d to month-end window of the quarter's last month (noted only)" % C.SCHEME_WINDOW_FROM_DAY)
        f["decision"], f["notes"] = decision, notes
        if decision != "ok" or state.get("params"):
            items.append({"id": "scheme-%s-%s" % (f["invoice_no"], f["sku_code"]), "kind": "scheme", "decision": decision,
                          "reason": " ".join(notes) + ". Scheme checks warn only and never block an order.",
                          "facts": ["invoice %s" % f["invoice_no"], "stockist %s" % f["stockist_code"], "SKU %s" % f["sku_code"], "scheme %s" % f["scheme_code"],
                                    "paid packs: %g" % f["paid"], "free packs: %g" % f["free"], "minimum: %g" % f["minimum"], "window paid: %g" % f["window_paid"]],
                          "evidence": [ev("paid packs", f["paid"], f["source"]), ev("free packs", f["free"], f["source"]), ev("minimum order (%g x average)" % C.SCHEME_MIN_ORDER_MULTIPLE, f["minimum"], "config SCHEME_MIN_ORDER_MULTIPLE; " + SALES),
                                       ev("average monthly paid purchases", f["avg_monthly_paid"], SALES), ev("whole-window paid packs", f["window_paid"], SALES)],
                          "owner": C.OWNERS["scheme"], "value_inr": f["value_inr"]})
    # K6 - free goods vs primary sales at PTS, whole portfolio, per quarter (CFO co-sign when above 3%)
    s = d.sales
    q = s.assign(q=((s["invoice_date"].dt.month - 4) % 12 // 3 + 1).astype(str), fy=np.where(s["invoice_date"].dt.month >= 4, s["invoice_date"].dt.year + 1, s["invoice_date"].dt.year))
    q["key"] = "Q" + q["q"] + " FY" + (q["fy"] % 100).astype(str).str.zfill(2)
    q["free_pts"] = q["free_qty"] * q["pts_inr"]
    q["sales_pts"] = q["invoiced_qty"] * q["pts_inr"]
    g = q.groupby("key").agg(free_pts=("free_pts", "sum"), sales_pts=("sales_pts", "sum")).reset_index()
    k6_rows = []
    for r in g.itertuples():
        res = R.evaluate_scheme_k6_portfolio_cap(float(r.free_pts), float(r.sales_pts))
        k6_rows.append({"quarter": r.key, "free_goods_pts_inr": round(float(r.free_pts), 0), "primary_sales_pts_inr": round(float(r.sales_pts), 0), "pct": res["pct"],
                        "exceeds_3pct": res["exceeds_3pct"], "requires_cfo_cosign": res["requires_cfo_cosign"], "source": SALES})
    order = sorted(k6_rows, key=lambda x: (x["quarter"][-2:], x["quarter"][:2]))
    latest = order[-1]
    if not state.get("params"):
        items.append({"id": "scheme-k6-%s" % latest["quarter"], "kind": "scheme", "decision": "flag_cfo_cosign" if latest["exceeds_3pct"] else "ok",
                      "reason": "K6: free goods across the whole portfolio, at PTS, against primary sales at PTS, for %s." % latest["quarter"],
                      "facts": ["quarter %s" % latest["quarter"], "free goods percent of primary sales: %g" % latest["pct"], "cap percent: %g" % (C.FREE_GOODS_CAP * 100)],
                      "evidence": [ev("free goods percent", latest["pct"], SALES), ev("cap percent", C.FREE_GOODS_CAP * 100, "Doc 2 4.4")], "owner": C.OWNERS["scheme"], "value_inr": 0})
    items.sort(key=lambda i: -i.get("value_inr", 0))
    if not flags:
        items = [{"id": "not-found", "kind": "query", "decision": "not_found", "reason": "No scheme-coded lines matched. Nothing is guessed.", "facts": ["filters: %s" % (state.get("params") or "none")],
                  "evidence": [ev("scheme lines", 0, SALES)], "owner": C.OWNERS["scheme"]}]
    if state.get("params"):
        shown = items
    else:   # the K6 portfolio item first, then a few of each kind (not ten of the same), then the rest by rupee value
        k6 = [i for i in items if i["id"].startswith("scheme-k6")]
        rest = [i for i in items if not i["id"].startswith("scheme-k6")]
        per_kind, counts, shown = max(1, C.TOP_N_EXPLAINED // 4), {}, list(k6)
        for i in rest:
            if counts.get(i["decision"], 0) < per_kind and len(shown) < C.TOP_N_EXPLAINED:
                shown.append(i); counts[i["decision"]] = counts.get(i["decision"], 0) + 1
        for i in rest:
            if len(shown) >= C.TOP_N_EXPLAINED:
                break
            if i not in shown:
                shown.append(i)
    summary = {"scheme_invoice_lines": len(flags), "needs_person": sum(f["decision"] == "needs_person" for f in flags), "below_minimum": sum(f["decision"] == "flag_below_minimum" for f in flags),
               "stock_warnings": sum(f["decision"] == "warn_stockist_stock" for f in flags), "latest_k6_quarter": latest["quarter"], "latest_k6_pct": latest["pct"], "items_explained": len(shown)}
    return {"items": shown, "summary": summary, "tables": {"k6_by_quarter": order, "scheme_lines": [f for f in flags if f["decision"] != "ok"][:C.TOP_N_ROWS_SHOWN]},
            "decision_log": ["scheme_checks: %d lines flagged or noted; K6 for %s is %.2f%% (cap %g%%)" % (len(items), latest["quarter"], latest["pct"], C.FREE_GOODS_CAP * 100)]}
