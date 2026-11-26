"""nodes_stock.py - the STOCK branch (Final Agent Design, "Stock branch").

Chain: prepare_data -> stock_position -> allocation_review -> expiry_checks -> dispatch_checks -> save_stock_results -> shared finish.

It runs as ONE straight chain over whole pandas tables (not graph loops). One bad row is marked and the rest continue.
The model explains only the top flagged items (TOP_N_EXPLAINED). The pilot recommends only: no write to SAP, no C&F-to-C&F
transfer is ever offered (S7), and "possible FEFO skip" is the strongest thing it will say (no warehouse data).
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from . import config as C
from . import rules as R
from .data import ev, get_data
from .state import SankalpState

SNAP, SALES = "cnf_stock_snapshot.csv", "primary_sales.csv"


def _window_start() -> pd.Timestamp:
    """First day of the DISPATCH_LOOKBACK_MONTHS window that ends at AS_OF_DATE (Jul 1 for 3 months to 30 Sep)."""
    return (pd.Timestamp(C.AS_OF_DATE).to_period("M") - (C.DISPATCH_LOOKBACK_MONTHS - 1)).to_timestamp()


# ------------------------------------------------------------------------------------------------
# prepare_data  D1.1, D1.2
# ------------------------------------------------------------------------------------------------

def prepare_data(state: SankalpState) -> Dict[str, Any]:
    """D1.1/D1.2 - load the extracts ONCE and build the clean tables the later steps use (never paste a CSV into a prompt).
    Normal monthly outward comes from primary_sales (non-scheme paid packs), NOT the snapshot's average-outward column (Kavita ruling)."""
    d = get_data()
    latest = d.snapshot["snapshot_date"].max()
    cur = d.snapshot[d.snapshot["snapshot_date"] == latest].copy()
    b = d.batch[["batch_no", "mfg_date"]].rename(columns={"mfg_date": "mfg"})
    cur = cur.merge(b, on="batch_no", how="left")
    cur["life_days"] = (cur["expiry_date"] - cur["mfg"]).dt.days           # Q6 assumption: RSL uses mfg-to-expiry
    cur["days_left"] = (cur["expiry_date"] - pd.Timestamp(C.AS_OF_DATE)).dt.days
    cur["pts"] = cur["sku_code"].map(d.sku["pts_inr"])
    cur["value_inr"] = cur["qty_on_hand_packs"] * cur["pts"]
    start, end = _window_start(), pd.Timestamp(C.AS_OF_DATE)
    s = d.sales[(d.sales["invoice_date"] >= start) & (d.sales["invoice_date"] <= end)]
    months = C.DISPATCH_LOOKBACK_MONTHS
    normal = s[s["scheme_code"].isna()].groupby(["cnf_code", "sku_code"])["invoiced_qty"].sum().div(months).rename("outward_m")
    # unmet orders: ordered once per invoice line; a repeated identical order (same stockist, SKU, quantity) counts ONCE
    lines = s.groupby(["invoice_no", "stockist_code", "cnf_code", "sku_code"]).agg(ordered=("ordered_qty", "first"), paid=("invoiced_qty", "sum")).reset_index()
    lines["unmet"] = (lines["ordered"] - lines["paid"]).clip(lower=0)
    unmet = lines[lines["unmet"] > 0].drop_duplicates(["stockist_code", "sku_code", "ordered"])
    unmet_m = unmet.groupby(["cnf_code", "sku_code"])["unmet"].sum().div(months).rename("unmet_m")
    return {"stock_df": {"cur": cur, "latest": latest, "sales_window": s, "normal": normal, "unmet": unmet_m, "lines": lines},
            "retries": 0, "line_results": [], "lines": [], "batch_flags": [], "dispatch_flags": [], "allocation_draft": [], "return_requests": [],
            "decision_log": ["prepare_data: snapshot %s (%d rows) and %d invoice rows in the 3-month window" % (str(latest)[:10], len(cur), len(s))]}


# ------------------------------------------------------------------------------------------------
# stock_position  D2.1 to D2.4
# ------------------------------------------------------------------------------------------------

def stock_position(state: SankalpState) -> Dict[str, Any]:
    """D2.1 blank batch with zero quantity = out of stock (Short). D2.2 zero outward cannot be divided (needs a person).
    D2.3 true demand = normal outward + unmet orders (a repeated unmet order counts once). D2.4 cover = stock / normal
    non-scheme monthly outward; above 2.0 months is EXCESS and goes to allocation review."""
    sd = state["stock_df"]
    cur = sd["cur"]
    pos = cur.groupby(["cnf_code", "sku_code"]).agg(stock=("qty_on_hand_packs", "sum"), value_inr=("value_inr", "sum"),
                                                     rows=("source_row", lambda x: ",".join(str(int(v)) for v in list(x)[:4]))).reset_index()
    pos = pos.merge(sd["normal"].reset_index(), on=["cnf_code", "sku_code"], how="left").merge(sd["unmet"].reset_index(), on=["cnf_code", "sku_code"], how="left")
    pos[["outward_m", "unmet_m"]] = pos[["outward_m", "unmet_m"]].fillna(0.0)
    pos["true_demand_m"] = pos["outward_m"] + pos["unmet_m"]
    pos["cover_months"] = np.where(pos["outward_m"] > 0, pos["stock"] / pos["outward_m"].replace(0, np.nan), np.nan)

    def status(r):
        if r["stock"] <= 0:
            return "short"
        if r["outward_m"] <= 0:
            return "needs_person"       # D2.2: zero outward cannot be divided
        return "excess" if r["cover_months"] > C.EXCESS_COVER_MONTHS else "ok"
    pos["status"] = pos.apply(status, axis=1)
    sd = {**sd, "pos": pos}
    return {"stock_df": sd, "decision_log": ["stock_position: %d C&F-SKU pairs: %d short, %d excess, %d zero-outward" % (
        len(pos), (pos["status"] == "short").sum(), (pos["status"] == "excess").sum(), (pos["status"] == "needs_person").sum())]}


# ------------------------------------------------------------------------------------------------
# allocation_review  D3.1 to D3.5
# ------------------------------------------------------------------------------------------------

def allocation_review(state: SankalpState) -> Dict[str, Any]:
    """D3.1 shares start from FY25 dispatches (labelled INFERRED), then reset each quarter from 6-month smoothed ordered packs.
    D3.2 share vs demand. D3.3 draft a change for Vaishali: top up to 2 months, one shipment <= 1.2 months. D3.4 never C&F to C&F.
    D3.5 CDC return only if RSL stays >= 60% after 14 days in transit and the SKU is worth >= INR 5 lakh (request for Subhajit, then Kavita)."""
    d = get_data()
    sd = state["stock_df"]
    pos, cur = sd["pos"], sd["cur"]
    sales = d.sales
    fy25 = sales[(sales["invoice_date"] >= pd.Timestamp(C.ALLOCATION_BASE_FROM)) & (sales["invoice_date"] <= pd.Timestamp(C.ALLOCATION_BASE_TO))]
    disp = fy25.assign(p=fy25["invoiced_qty"] + fy25["free_qty"]).groupby(["cnf_code", "sku_code"])["p"].sum()
    share_fy25 = (disp / disp.groupby(level="sku_code").transform("sum")).rename("share_fy25")
    # quarter reset: the 6 months BEFORE the current quarter, ordered packs counted once per invoice line
    q_start = pd.Timestamp(C.AS_OF_DATE).to_period("Q").start_time            # first day of the current quarter (1 Jul)
    w_start = q_start - pd.DateOffset(months=C.SHARE_SMOOTHING_MONTHS)
    win = sales[(sales["invoice_date"] >= w_start) & (sales["invoice_date"] < q_start)]
    ordered = win.groupby(["invoice_no", "cnf_code", "sku_code"])["ordered_qty"].first().reset_index().groupby(["cnf_code", "sku_code"])["ordered_qty"].sum()
    share_reset = (ordered / ordered.groupby(level="sku_code").transform("sum")).rename("share_reset")
    pos = pos.merge(share_fy25.reset_index(), on=["cnf_code", "sku_code"], how="left").merge(share_reset.reset_index(), on=["cnf_code", "sku_code"], how="left")
    tot = pos.groupby("sku_code")["true_demand_m"].transform("sum")
    pos["share_demand"] = np.where(tot > 0, pos["true_demand_m"] / tot, np.nan)
    pos["next_shipment"] = (C.TOP_UP_MONTHS * pos["outward_m"] - pos["stock"]).clip(lower=0).clip(upper=C.MAX_SHIPMENT_MONTHS * pos["outward_m"]).round()
    draft: List[Dict[str, Any]] = []
    for r in pos[pos["status"].isin(["excess", "short"])].itertuples():
        action = ("Stop topping up. Current share looks higher than demand: ask planning to review the share." if r.status == "excess"
                  else "Out of stock: ship up to %d packs (top up to %d months, one shipment at most %.1f months)." % (r.next_shipment, C.TOP_UP_MONTHS, C.MAX_SHIPMENT_MONTHS))
        draft.append({"cnf_code": r.cnf_code, "sku_code": r.sku_code, "status": r.status, "stock_packs": float(r.stock), "monthly_outward": round(float(r.outward_m), 1),
                      "unmet_per_month": round(float(r.unmet_m), 1), "cover_months": None if pd.isna(r.cover_months) else round(float(r.cover_months), 2),
                      "share_fy25": None if pd.isna(r.share_fy25) else round(float(r.share_fy25), 3), "share_reset": None if pd.isna(r.share_reset) else round(float(r.share_reset), 3),
                      "share_demand": None if pd.isna(r.share_demand) else round(float(r.share_demand), 3), "shares_label": "inferred (allocation tab not in the extracts)",
                      "action": action, "owner": "Vaishali Kapoor", "source": "%s rows %s; %s (3-month window)" % (SNAP, r.rows, SALES)})
    # CDC return requests: one row per C&F and batch, with all its reasons
    reqs: Dict[tuple, Dict[str, Any]] = {}
    for r in pos[pos["status"] == "excess"].itertuples():
        b = cur[(cur["cnf_code"] == r.cnf_code) & (cur["sku_code"] == r.sku_code) & (cur["qty_on_hand_packs"] > 0) & cur["mfg"].notna()].copy()
        if b.empty:
            continue
        b["rsl_after"] = (b["days_left"] - C.CDC_RETURN_TRANSIT_DAYS) / b["life_days"]
        ok = b[b["rsl_after"] >= C.MIN_RSL]
        sku_value = float(ok["value_inr"].sum())
        for x in ok.itertuples():
            res = R.evaluate_cdc_return_eligibility(float(r.cover_months), float(x.rsl_after) * 100, sku_value)
            if res["eligible_for_cdc_return"]:
                key = (x.cnf_code, x.batch_no)
                row = reqs.setdefault(key, {"cnf_code": x.cnf_code, "sku_code": x.sku_code, "batch_no": x.batch_no, "qty": 0.0, "reasons": [],
                                            "owner": "Subhajit Banerjee, then Kavita Rao", "source": "%s row %d" % (SNAP, int(x.source_row))})
                row["qty"] = float(x.qty_on_hand_packs)
                for why in ("excess cover %.2f months (limit %.1f)" % (r.cover_months, C.EXCESS_COVER_MONTHS),
                            "RSL %.0f%% after %d days in transit (floor %.0f%%)" % (x.rsl_after * 100, C.CDC_RETURN_TRANSIT_DAYS, C.MIN_RSL * 100),
                            "SKU value INR %s (minimum INR %s)" % (format(int(sku_value), ","), format(C.CDC_RETURN_MIN_VALUE_INR, ","))):
                    if why not in row["reasons"]:
                        row["reasons"].append(why)
    sd = {**sd, "pos": pos}
    return {"stock_df": sd, "allocation_draft": draft, "return_requests": list(reqs.values()),
            "decision_log": ["allocation_review: %d allocation drafts for Vaishali, %d CDC return requests (never C&F to C&F)" % (len(draft), len(reqs))]}


# ------------------------------------------------------------------------------------------------
# expiry_checks  D4.1 to D4.4
# ------------------------------------------------------------------------------------------------

def expiry_checks(state: SankalpState) -> Dict[str, Any]:
    """D4.1 days to expiry and RSL for every batch on hand. D4.2 under 60 days: BLOCKED, do not pick. RSL under 70%: weekly early warning.
    D4.3 RSL under 60%: AT RISK. D4.4 a batch that will not sell before reaching 60% is AT RISK (sell-through in FEFO order)."""
    sd = state["stock_df"]
    cur, pos = sd["cur"], sd["pos"]
    b = cur[(cur["qty_on_hand_packs"] > 0) & cur["batch_no"].notna()].copy()
    # the snapshot can hold one batch on two rows (e.g. two bins): add them up so a batch is judged once
    b = (b.groupby(["cnf_code", "sku_code", "batch_no"], as_index=False)
          .agg(qty_on_hand_packs=("qty_on_hand_packs", "sum"), value_inr=("value_inr", "sum"), source_row=("source_row", "first"), expiry_date=("expiry_date", "first"),
               mfg=("mfg", "first"), life_days=("life_days", "first"), days_left=("days_left", "first"), pts=("pts", "first")))
    b = b.merge(pos[["cnf_code", "sku_code", "outward_m"]], on=["cnf_code", "sku_code"], how="left")
    b = b.sort_values(["cnf_code", "sku_code", "expiry_date"])
    b["cum_qty"] = b.groupby(["cnf_code", "sku_code"])["qty_on_hand_packs"].cumsum()
    flags: List[Dict[str, Any]] = []
    for r in b.itertuples():
        if pd.isna(r.life_days) or r.life_days <= 0:
            flags.append({"cnf_code": r.cnf_code, "sku_code": r.sku_code, "batch_no": r.batch_no, "status": "needs_person", "reason": "BATCH_NOT_IN_MASTER",
                          "qty": float(r.qty_on_hand_packs), "value_inr": float(r.value_inr), "source": "%s row %d" % (SNAP, int(r.source_row))})
            continue
        rsl = R.rsl_fraction(r.expiry_date, r.mfg, C.AS_OF_DATE)
        st = R.batch_status(int(r.days_left), rsl)
        reason = {"blocked": "under %d days to expiry: do not pick (X2)" % C.BLOCK_DAYS, "at_risk": "RSL %.1f%% is below the %.0f%% floor (X1)" % (rsl * 100, C.MIN_RSL * 100),
                  "early_warning": "RSL %.1f%% is below the %.0f%% early-warning level" % (rsl * 100, C.EARLY_WARNING_RSL * 100), "ok": ""}[st]
        months_to_60 = (r.days_left - C.MIN_RSL * r.life_days) / C.DAYS_PER_MONTH
        sell_months = (r.cum_qty / r.outward_m) if (r.outward_m and r.outward_m > 0) else float("inf")
        if st in ("ok", "early_warning") and sell_months > months_to_60:
            st, reason = "at_risk", "will not sell before reaching %.0f%% RSL: %.1f months to sell through vs %.1f months left (X1)" % (C.MIN_RSL * 100, min(sell_months, 999), months_to_60)
        if st != "ok":
            flags.append({"cnf_code": r.cnf_code, "sku_code": r.sku_code, "batch_no": r.batch_no, "qty": float(r.qty_on_hand_packs), "expiry_date": str(r.expiry_date)[:10],
                          "days_left": int(r.days_left), "rsl_pct": round(rsl * 100, 1), "status": st, "reason": reason, "value_inr": round(float(r.value_inr), 0),
                          "options": "sell through, or return to the CDC under the D3.5 limits (Subhajit, then Kavita decide)" if st == "at_risk" else
                                     ("moved to blocked stock, destroy and write off (CFO decides)" if st == "blocked" else "weekly early warning to the RDM and Kavita"),
                          "source": "%s row %d" % (SNAP, int(r.source_row))})
    sd = {**sd, "batches_on_hand": b}
    return {"stock_df": sd, "batch_flags": flags, "decision_log": ["expiry_checks: %d batches on hand, %d flagged (%d blocked, %d at risk, %d early warning)" % (
        len(b), len(flags), sum(f["status"] == "blocked" for f in flags), sum(f["status"] == "at_risk" for f in flags), sum(f["status"] == "early_warning" for f in flags))]}


# ------------------------------------------------------------------------------------------------
# dispatch_checks  D5.1 to D5.3, Hooghly pick list
# ------------------------------------------------------------------------------------------------

def dispatch_checks(state: SankalpState) -> Dict[str, Any]:
    """D5.1 RSL below 60% on the invoice date: FLAG (needs the stockist's agreement, not a silent block). D5.2 dispatched with
    under 60 days to expiry: flag breach. D5.3 a newer batch billed while an older one was held at the prior month-end:
    flag 'POSSIBLE FEFO skip' (no warehouse data, month-end stock only). Hooghly (CF-E01) also gets a manual oldest-expiry pick list."""
    d = get_data()
    sd = state["stock_df"]
    s = sd["sales_window"]
    s = s[(s["invoiced_qty"] > 0) & s["batch_no"].notna()].merge(d.batch[["batch_no", "mfg_date", "expiry_date"]], on="batch_no", how="left")
    s["life"] = (s["expiry_date"] - s["mfg_date"]).dt.days
    s["dte"] = (s["expiry_date"] - s["invoice_date"]).dt.days
    s["rsl"] = s["dte"] / s["life"]
    # held earliest-expiry batch at the latest snapshot BEFORE each invoice (monthly snapshots only, from Apr 2026)
    snap = d.snapshot[(d.snapshot["qty_on_hand_packs"] > 0) & d.snapshot["batch_no"].notna() & (d.snapshot["snapshot_date"] >= pd.Timestamp(C.MONTHLY_SNAPSHOTS_FROM))]
    idx = snap.groupby(["snapshot_date", "cnf_code", "sku_code"])["expiry_date"].idxmin()
    held = snap.loc[idx, ["snapshot_date", "cnf_code", "sku_code", "batch_no", "expiry_date", "qty_on_hand_packs", "source_row"]]
    held.columns = ["snap_date", "cnf_code", "sku_code", "held_batch", "held_exp", "held_qty", "held_row"]
    dates = np.sort(held["snap_date"].unique())
    pos = np.searchsorted(dates, s["invoice_date"].values, side="left") - 1
    s["snap_date"] = [dates[p] if p >= 0 else pd.NaT for p in pos]
    s = s.merge(held, on=["snap_date", "cnf_code", "sku_code"], how="left")
    gap = (s["expiry_date"] - s["held_exp"]).dt.days
    s["fefo_skip"] = (gap > C.FEFO_SKIP_GAP_DAYS) & (s["held_batch"] != s["batch_no"]) & (s["held_qty"] >= s["invoiced_qty"])
    flags: List[Dict[str, Any]] = []
    bad = s[(s["rsl"] < C.MIN_RSL) | (s["dte"] < C.BLOCK_DAYS) | s["fefo_skip"]]
    for r in bad.itertuples():
        kinds = []
        if r.rsl < C.MIN_RSL:
            kinds.append("SHORT_SHELF_LIFE_AT_BILLING")
        if r.dte < C.BLOCK_DAYS:
            kinds.append("DISPATCHED_UNDER_%d_DAYS" % C.BLOCK_DAYS)
        if r.fefo_skip:
            kinds.append("POSSIBLE_FEFO_SKIP")
        flags.append({"invoice_no": r.invoice_no, "invoice_date": str(r.invoice_date)[:10], "cnf_code": r.cnf_code, "stockist_code": r.stockist_code, "sku_code": r.sku_code,
                      "batch_no": r.batch_no, "qty": float(r.invoiced_qty), "rsl_pct": round(float(r.rsl) * 100, 1), "days_to_expiry": int(r.dte), "flags": kinds,
                      "held_older_batch": r.held_batch if r.fefo_skip else None, "held_older_expiry": str(r.held_exp)[:10] if r.fefo_skip else None,
                      "value_inr": round(float(r.net_value_inr), 0), "source": "%s row %d" % (SALES, int(r.source_row)),
                      "held_source": ("%s row %d" % (SNAP, int(r.held_row))) if r.fefo_skip else None})
    # Hooghly manual pick list until WMS Phase 2: oldest expiry first for every SKU with a batch under the early-warning level
    b = sd["batches_on_hand"]
    e01 = b[(b["cnf_code"] == C.HOOGHLY_CNF) & b["life_days"].notna()].copy()
    e01["rsl"] = e01["days_left"] / e01["life_days"]
    skus = e01[e01["rsl"] < C.EARLY_WARNING_RSL]["sku_code"].unique()
    pick = e01[e01["sku_code"].isin(skus)].sort_values(["sku_code", "expiry_date"])
    pick_list = [{"sku_code": r.sku_code, "batch_no": r.batch_no, "qty": float(r.qty_on_hand_packs), "expiry_date": str(r.expiry_date)[:10], "rsl_pct": round(float(r.rsl) * 100, 1),
                  "pick_order": i + 1, "source": "%s row %d" % (SNAP, int(r.source_row))} for i, r in enumerate(pick.itertuples())]
    sd = {**sd, "dispatch_lines": s, "pick_list": pick_list}
    per_cnf = s.groupby("cnf_code").agg(lines=("fefo_skip", "size"), possible_fefo_skips=("fefo_skip", "sum"))
    per_cnf["possible_fefo_skip_pct"] = (100 * per_cnf["possible_fefo_skips"] / per_cnf["lines"]).round(1)
    return {"stock_df": sd, "dispatch_flags": flags, "tables": {"fefo_by_cnf": per_cnf.reset_index().to_dict("records"), "hooghly_pick_list": pick_list[:C.TOP_N_ROWS_SHOWN * 2]},
            "decision_log": ["dispatch_checks: %d invoice lines checked, %d flagged; Hooghly pick list has %d batches (Pradip Ghosh, cc Subhajit, 2-day confirmation)" % (len(s), len(flags), len(pick_list))]}


# ------------------------------------------------------------------------------------------------
# save_stock_results
# ------------------------------------------------------------------------------------------------

def _item(id_, kind, decision, reason, facts, evidence):
    return {"id": id_, "kind": kind, "decision": decision, "reason": reason, "facts": facts, "evidence": evidence, "owner": C.OWNERS["stock"]}


def save_stock_results(state: SankalpState) -> Dict[str, Any]:
    """Save the tables and pick the items the shared finish will explain: the TOP_N_EXPLAINED by rupee value, or, when the
    screen filtered by C&F / SKU / batch / invoice / stockist, exactly the matching records (and 'not found' if there are none)."""
    sd = state["stock_df"]
    p = state.get("params") or {}
    pos, cur = sd["pos"], sd["cur"]
    bf, df_, reqs = state.get("batch_flags", []), state.get("dispatch_flags", []), state.get("return_requests", [])
    items: List[Dict[str, Any]] = []
    filt = {k: str(v).upper() for k, v in p.items() if k in ("cnf_code", "sku_code", "batch_no", "invoice_no", "stockist_code") and v}

    def _match(row: Dict[str, Any], keys: tuple) -> bool:
        """A record matches only if it can answer EVERY filter the screen gave (a batch record cannot answer an invoice filter)."""
        return all(k in keys and str(row.get(k, "")).upper() == v for k, v in filt.items())

    if filt:
        if "cnf_code" in filt and "sku_code" in filt and "batch_no" not in filt and "invoice_no" not in filt:
            for r in pos[(pos["cnf_code"] == filt["cnf_code"]) & (pos["sku_code"] == filt["sku_code"])].itertuples():
                dec = {"short": "flag_short", "excess": "flag_excess", "needs_person": "needs_person", "ok": "ok"}[r.status]
                items.append(_item("pos-%s-%s" % (r.cnf_code, r.sku_code), "stock_position", dec,
                                   "Stock position %s at %s on %s." % (r.sku_code, r.cnf_code, str(sd["latest"])[:10]),
                                   ["stock packs: %g" % r.stock, "normal monthly outward: %.1f" % r.outward_m, "unmet orders per month: %.1f" % r.unmet_m,
                                    "cover months: %s" % ("n/a" if pd.isna(r.cover_months) else "%.2f" % r.cover_months)],
                                   [ev("stock on hand", float(r.stock), "%s rows %s" % (SNAP, r.rows)), ev("normal monthly outward", round(float(r.outward_m), 1), SALES),
                                    ev("excess limit (months)", C.EXCESS_COVER_MONTHS, "Doc 3 Sch. 2 2.2; ruling (Kavita)")]))
        for f in bf:
            if _match(f, ("cnf_code", "sku_code", "batch_no")):
                items.append(_item("batch-%s-%s" % (f["cnf_code"], f["batch_no"]), "batch", "flag_" + f["status"], f["reason"],
                                   ["batch %s" % f["batch_no"], "qty: %g" % f["qty"], "RSL percent: %s" % f.get("rsl_pct"), "days to expiry: %s" % f.get("days_left")],
                                   [ev("RSL percent", f.get("rsl_pct"), f["source"]), ev("expiry date", f.get("expiry_date"), f["source"])]))
        if "batch_no" in filt and not (set(filt) - {"cnf_code", "sku_code", "batch_no"}) and not any(i["kind"] == "batch" for i in items):
            b = sd["batches_on_hand"]
            for r in b[b["batch_no"] == filt["batch_no"]].itertuples():
                items.append(_item("batch-%s-%s" % (r.cnf_code, r.batch_no), "batch", "ok", "Batch %s is not flagged." % r.batch_no, ["qty: %g" % r.qty_on_hand_packs],
                                   [ev("qty on hand", float(r.qty_on_hand_packs), "%s row %d" % (SNAP, int(r.source_row)))]))
        for f in df_:
            if _match(f, ("cnf_code", "sku_code", "batch_no", "invoice_no", "stockist_code")):
                dec = "flag_possible_fefo_skip" if "POSSIBLE_FEFO_SKIP" in f["flags"] else "flag_" + f["flags"][0].lower()
                ex = [ev("dispatched batch", f["batch_no"], f["source"]), ev("quantity", f["qty"], f["source"])]
                facts = ["invoice %s" % f["invoice_no"], "batch %s" % f["batch_no"], "qty: %g" % f["qty"], "invoice date: %s" % f["invoice_date"]]
                if f["held_older_batch"]:
                    ex.append(ev("older batch held at the prior month-end", f["held_older_batch"], f["held_source"]))
                    ex.append(ev("older batch expiry", f["held_older_expiry"], f["held_source"]))
                    facts += ["older batch held: %s" % f["held_older_batch"], "older batch expiry: %s" % f["held_older_expiry"]]
                why = ("POSSIBLE only: no warehouse data, month-end stock only." if f["held_older_batch"] else
                       "RSL %.1f%% on the invoice date is below the %.0f%% floor (X1, Doc 2 7.1): needs the stockist's agreement, not a silent block." % (f["rsl_pct"], C.MIN_RSL * 100))
                items.append(_item("disp-%s-%s" % (f["invoice_no"], f["batch_no"]), "dispatch", dec, why, facts, ex))
        if "invoice_no" in filt or "stockist_code" in filt:
            lines = sd["lines"]
            q = lines.copy()
            if "invoice_no" in filt:
                q = q[q["invoice_no"] == filt["invoice_no"]]
            if "stockist_code" in filt:
                q = q[q["stockist_code"] == filt["stockist_code"]]
            if "sku_code" in filt:
                q = q[q["sku_code"] == filt["sku_code"]]
            for r in q[q["unmet"] > 0].head(C.TOP_N_EXPLAINED).itertuples():
                items.append(_item("unmet-%s-%s" % (r.invoice_no, r.sku_code), "unmet_order", "flag_unmet_order",
                                   "Order line supplied less than ordered: shown as unmet demand, not low demand.",
                                   ["invoice %s" % r.invoice_no, "ordered: %g" % r.ordered, "supplied: %g" % r.paid],
                                   [ev("ordered", float(r.ordered), SALES), ev("supplied (paid packs)", float(r.paid), SALES)]))
        if not items:
            items.append(_item("not-found", "query", "not_found", "No matching record was found in the extracts. Nothing is guessed.",
                               ["filters: " + ", ".join("%s=%s" % (k, v) for k, v in filt.items())], [ev("filters", str(filt), "no matching rows")]))
    else:
        cand: List[Dict[str, Any]] = []
        for f in bf:
            if f["status"] in ("blocked", "at_risk"):
                cand.append((f["value_inr"], _item("batch-%s-%s" % (f["cnf_code"], f["batch_no"]), "batch", "flag_" + f["status"], f["reason"],
                             ["%s batch %s at %s" % (f["sku_code"], f["batch_no"], f["cnf_code"]), "qty: %g" % f["qty"], "RSL percent: %s" % f["rsl_pct"], "value INR: %s" % format(int(f["value_inr"]), ",")],
                             [ev("RSL percent", f["rsl_pct"], f["source"]), ev("value INR", f["value_inr"], f["source"])])))
        for r in pos[pos["status"] == "excess"].itertuples():
            cand.append((float(r.value_inr), _item("excess-%s-%s" % (r.cnf_code, r.sku_code), "stock_position", "flag_excess", "Cover is above the %.1f-month limit." % C.EXCESS_COVER_MONTHS,
                         ["%s at %s" % (r.sku_code, r.cnf_code), "stock packs: %g" % r.stock, "cover months: %.2f" % r.cover_months],
                         [ev("cover months", round(float(r.cover_months), 2), "%s rows %s; %s" % (SNAP, r.rows, SALES))])))
        for row in sd["pos"][sd["pos"]["status"] == "short"].sort_values("unmet_m", ascending=False).head(C.TOP_N_EXPLAINED).itertuples():
            cand.append((float(row.unmet_m) * 100.0, _item("short-%s-%s" % (row.cnf_code, row.sku_code), "stock_position", "flag_short", "Out of stock with unmet orders.",
                         ["%s at %s" % (row.sku_code, row.cnf_code), "unmet orders per month: %.1f" % row.unmet_m],
                         [ev("unmet orders per month", round(float(row.unmet_m), 1), SALES)])))
        per = pd.DataFrame(sd["dispatch_lines"]).groupby("cnf_code").agg(n=("fefo_skip", "size"), skips=("fefo_skip", "sum"))
        for c_, r in per.iterrows():
            pct = round(100.0 * r["skips"] / r["n"], 1)
            cand.append((float(r["skips"]) * 1000.0, _item("fefo-%s" % c_, "dispatch", "flag_possible_fefo_skip", "POSSIBLE only: month-end stock, no warehouse data.",
                         ["%s: %d of %d invoice lines show an older batch held" % (c_, r["skips"], r["n"]), "possible FEFO skip percent: %g" % pct],
                         [ev("possible FEFO skip lines", int(r["skips"]), SALES + " and " + SNAP), ev("invoice lines checked", int(r["n"]), SALES)])))
        # a few of each kind first (so the screen is not one kind only), then fill up to TOP_N_EXPLAINED by rupee value
        cand.sort(key=lambda x: -x[0])
        per_kind = max(1, C.TOP_N_EXPLAINED // 4)
        taken, counts = [], {}
        for v, it in cand:
            k = it["decision"]
            if counts.get(k, 0) < per_kind:
                taken.append((v, it)); counts[k] = counts.get(k, 0) + 1
        for v, it in cand:
            if len(taken) >= C.TOP_N_EXPLAINED:
                break
            if all(it is not t[1] for t in taken):
                taken.append((v, it))
        items = [it for _, it in sorted(taken, key=lambda x: -x[0])[:C.TOP_N_EXPLAINED]]
    summary = {
        "snapshot_date": str(sd["latest"])[:10], "pairs": int(len(pos)), "short_pairs": int((pos["status"] == "short").sum()), "excess_pairs": int((pos["status"] == "excess").sum()),
        "zero_outward_pairs": int((pos["status"] == "needs_person").sum()), "batches_blocked": sum(f["status"] == "blocked" for f in bf),
        "batches_at_risk": sum(f["status"] == "at_risk" for f in bf), "batches_early_warning": sum(f["status"] == "early_warning" for f in bf),
        "value_at_risk_inr": round(float(sum(f["value_inr"] for f in bf if f["status"] in ("blocked", "at_risk"))), 0),
        "dispatch_lines_flagged": len(df_), "cdc_return_requests": len(reqs), "allocation_drafts": len(state.get("allocation_draft", [])),
        "items_explained": len(items), "shares_label": "inferred",
    }
    tables = dict(state.get("tables", {}))
    tables.update({"batch_flags": sorted(bf, key=lambda x: -x.get("value_inr", 0))[:C.TOP_N_ROWS_SHOWN], "dispatch_flags": df_[:C.TOP_N_ROWS_SHOWN],
                   "allocation_draft": state.get("allocation_draft", [])[:C.TOP_N_ROWS_SHOWN], "return_requests": reqs[:C.TOP_N_ROWS_SHOWN]})
    return {"items": items, "summary": summary, "tables": tables,
            "decision_log": ["save_stock_results: %d items go to the shared finish (top %d by value, or the filtered records)" % (len(items), C.TOP_N_EXPLAINED)]}
