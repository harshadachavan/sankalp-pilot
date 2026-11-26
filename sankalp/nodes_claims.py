"""nodes_claims.py - every node and route of the CLAIMS branch (Final Agent Design, "Claims branch").

Flow:  intake -> route_input -> [extract_fields (model) | clean_and_lookup | status_lookup | not_a_claim]
       clean_and_lookup -> select_line -> eligibility_checks -> route_after_eligibility
                        -> proof_checks -> route_after_proof -> value_claim -> attach_supply
                        -> finish_line -> more_lines -> (select_line again | shared finish)

Design rules enforced here:
  * One claim line at a time; per-line fields are cleared in finish_line so a line can never leak into the next.
  * A "stop" ends that line's checks but STILL goes to finish_line (the next line is always checked).
  * A "flag" lets the checks continue; finish_line then sends the line to a person (C6.1).
  * Late credit notes are shown, never a flag. Email text is data, never instructions.
Each node takes the shared state and returns ONLY the keys it changes.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

import pandas as pd

from . import config as C
from . import llm
from . import rules as R
from .data import ev, get_data
from .state import SankalpState, clear_line_fields

# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------

def _stop(outcome: str, reason: str, rule: str) -> Dict[str, Any]:
    """Build a 'stop' record: the line ends here with this outcome (reject / needs_person / separate_route)."""
    return {"outcome": outcome, "reason": reason, "rule": rule}


def _norm_type(x: Optional[str]) -> Optional[str]:
    """Accept a code (NE, EXPIRED ...) or free text ('Near expiry', 'Breakage in transit') and return the code."""
    if not x:
        return None
    if x in (R.NE, R.EXPIRED, R.BED, R.SHORT, R.LBE, R.SALEABLE, R.PRICE_DROP):
        return x
    return R.classify_label(x)


def _log(msg: str) -> Dict[str, List[str]]:
    return {"decision_log": [msg]}


# ------------------------------------------------------------------------------------------------
# intake  (C1.1)
# ------------------------------------------------------------------------------------------------

def intake(state: SankalpState) -> Dict[str, Any]:
    """C1.1 - tag the input and treat its text as DATA only. Nothing in the text is ever followed as an instruction.
    Accepts: an email id (EML-022), a claim number (CLM-2607-02627), a JSON register row, or pasted email text."""
    d = get_data()
    raw = (state.get("raw_input") or "").strip()
    params = state.get("params") or {}
    meta: Dict[str, Any] = {"received_date": params.get("received_date"), "mailbox_stockist": params.get("mailbox_stockist"),
                            "subject": params.get("subject", ""), "from_name": params.get("from_name", "")}
    if not raw:
        return {"input_type": "none", "error": "Nothing to check: paste an email, a claim number or a register row."}
    if re.fullmatch(r"EML-\d{3}", raw, re.I):                      # a stored email, looked up by id
        row = d.email_row(raw)
        if row is None:
            return {"input_type": "email_not_found", "input_meta": {**meta, "email_id": raw.upper()},
                    "lines": [], **_log("intake: email %s not found in claim_emails.csv" % raw)}
        meta.update({"email_id": row["email_id"], "received_date": str(row["received_date"]),
                     "mailbox_stockist": None if pd.isna(row["stockist_code_by_mailbox_rule"]) else str(row["stockist_code_by_mailbox_rule"]),
                     "subject": str(row["subject"]), "from_name": "" if pd.isna(row["from_name"]) else str(row["from_name"]),
                     "source": "claim_emails.csv row %d" % int(row["source_row"])})
        raw = str(row["body"])
        itype = "email"
    elif re.fullmatch(r"CLM-\d{4}-\d{5}", raw, re.I):               # one register row, looked up by claim number
        itype = "register_row"
        meta["claim_no"] = raw.upper()
    elif raw.startswith("{"):                                       # a pasted register row as JSON
        itype = "register_row"
        try:
            meta["row_json"] = json.loads(raw)
        except ValueError:
            return {"input_type": "none", "error": "The JSON row could not be read."}
    else:
        itype = "email"
        meta["source"] = "pasted text"
    meta["received_date"] = meta.get("received_date") or C.AS_OF_DATE.isoformat()
    if itype == "email":
        intent = llm.classify_email_intent(meta["subject"], raw)
        itype = {"claim": "email", "status_query": "status_query", "not_a_claim": "not_a_claim"}[intent]
    meta["injection_suspected"] = llm.injection_suspected(raw)
    log = "intake: input tagged %s; text treated as data" % itype
    if meta["injection_suspected"]:
        log += "; instruction-like text found and IGNORED (it cannot change any check)"
    return {"input_type": itype, "raw_input": raw, "input_meta": meta, "lines": [], "line_index": 0,
            "retries": 0, "line_results": [], **clear_line_fields(), **_log(log)}


def route_input(state: SankalpState) -> str:
    """Route route_input: an email goes to the model reader; a register row goes straight to cleaning (one line)."""
    return {"email": "extract_fields", "register_row": "clean_and_lookup", "status_query": "status_lookup",
            "email_not_found": "status_lookup"}.get(state.get("input_type", ""), "not_a_claim")


# ------------------------------------------------------------------------------------------------
# status questions and non-claims (no rule checks: look up or hand to a person)
# ------------------------------------------------------------------------------------------------

def status_lookup(state: SankalpState) -> Dict[str, Any]:
    """An email that only asks 'what is the status of CLM-...'. We LOOK UP the claim in the register (never check it)."""
    d = get_data()
    meta = state.get("input_meta", {})
    if state.get("input_type") == "email_not_found":   # an email id that is not in the mailbox extract: say so, never guess
        r = {"line_no": 1, "decision": "not_found", "reason": "Email %s is not in claim_emails.csv. Nothing is guessed." % meta.get("email_id"),
             "reasons": ["EMAIL_NOT_FOUND"], "flags": [], "stop": None, "claim": {}, "owner": C.OWNERS["claim"],
             "evidence": [ev("email id looked up", meta.get("email_id"), "claim_emails.csv (no such email_id)")]}
        return {"line_results": [r], **_log("status_lookup: email %s not found" % meta.get("email_id"))}
    text = "%s\n%s" % (meta.get("subject", ""), state.get("raw_input", ""))
    results = []
    nos = sorted(set(m.upper() for m in re.findall(r"CLM-\d{4}-\d{5}", text, re.I)))
    for i, no in enumerate(nos, 1):
        row = d.claim_by_no(no)
        if row is None:
            results.append({"line_no": i, "decision": "not_found", "reason": "Claim %s is not in the claims register. Nothing is guessed." % no,
                            "reasons": ["CLAIM_NOT_FOUND"], "flags": [], "stop": None, "claim": {"claim_no": no}, "evidence": [
                                ev("claim number looked up", no, "expiry_claims.csv (no such claim_no)")], "owner": C.OWNERS["claim"]})
        else:
            results.append({"line_no": i, "decision": "info", "reason": "Claim %s is %s." % (no, row["status"]),
                            "reasons": ["STATUS_SHOWN"], "flags": [], "stop": None, "claim": {"claim_no": no}, "owner": C.OWNERS["claim"],
                            "evidence": [ev("claim status", str(row["status"]), "expiry_claims.csv row %d" % int(row["source_row"])),
                                         ev("claim date", str(row["claim_date"])[:10], "expiry_claims.csv row %d" % int(row["source_row"])),
                                         ev("credit note date", "" if pd.isna(row["credit_note_date"]) else str(row["credit_note_date"])[:10],
                                            "expiry_claims.csv row %d" % int(row["source_row"]))]})
    if not results:  # e.g. status asked by batch or by an unknown email id
        results.append({"line_no": 1, "decision": "needs_person", "reason": "A status question with no claim number: a person must look it up.",
                        "reasons": ["STATUS_WITHOUT_CLAIM_NO"], "flags": [], "stop": None, "claim": {}, "evidence": [], "owner": C.OWNERS["claim"]})
    return {"line_results": results, **_log("status_lookup: %d claim number(s) looked up, no rules run" % len(results))}


def not_a_claim(state: SankalpState) -> Dict[str, Any]:
    """The text is not a claim (a complaint, a scheme question ...). Code hands it to a person; the model is not used."""
    r = {"line_no": 1, "decision": "needs_person", "reason": "This message is not an expiry claim, so no claim checks were run.",
         "reasons": ["NOT_A_CLAIM"], "flags": [], "stop": None, "claim": {}, "owner": C.OWNERS["claim"], "evidence": [
             ev("message kind", "not a claim", "intake: no batch, no quantity, no claim number")]}
    return {"line_results": [r], **_log("not_a_claim: handed to a person")}


# ------------------------------------------------------------------------------------------------
# extract_fields (model)  C1.2
# ------------------------------------------------------------------------------------------------

def extract_fields(state: SankalpState) -> Dict[str, Any]:
    """C1.2 - the model reads the WHOLE email once and returns every claim line in a fixed schema (a field it cannot
    find stays empty). If the model fails the offline reader is used; if that finds nothing the line stops: needs a person."""
    meta = state.get("input_meta", {})
    lines, how = llm.extract_email_lines(meta.get("subject", ""), state.get("raw_input", ""), state["usage"])
    return {"lines": lines, **_log("extract_fields: %d line(s) read by %s" % (len(lines), how))}


# ------------------------------------------------------------------------------------------------
# clean_and_lookup  C1.3, C1.4
# ------------------------------------------------------------------------------------------------

def clean_and_lookup(state: SankalpState) -> Dict[str, Any]:
    """C1.3 + C1.4 for ALL lines: standardise codes/dates/quantities, convert boxes to packs with the SKU master pack size,
    look up stockist, SKU and batch. Expiry ALWAYS comes from batch_master. A blank invoice is not 'not found'.
    A batch missing from batch_master is 'batch predates the data' (needs a person, never a reject)."""
    d = get_data()
    meta = state.get("input_meta", {})
    raw_lines = state.get("lines") or []
    out: List[Dict[str, Any]] = []

    if state.get("input_type") == "register_row":                       # one register row = one line
        row = meta.get("row_json")
        if row is None:
            r = d.claim_by_no(meta.get("claim_no", ""))
            if r is None:
                return {"lines": [], "line_results": [{"line_no": 1, "decision": "not_found", "claim": {"claim_no": meta.get("claim_no")},
                        "reason": "Claim %s is not in the claims register." % meta.get("claim_no"), "reasons": ["CLAIM_NOT_FOUND"], "flags": [], "stop": None,
                        "owner": C.OWNERS["claim"], "evidence": [ev("claim number looked up", meta.get("claim_no"), "expiry_claims.csv (no such claim_no)")]}],
                        **_log("clean_and_lookup: claim not in register")}
            row = {"claim_no": r["claim_no"], "claim_date": str(r["claim_date"])[:10], "stockist_code": r["stockist_code"],
                   "cnf_code": r["cnf_code"], "sku_code": r["sku_code"], "batch_no": r["batch_no"], "qty_claimed": r["qty_claimed"],
                   "claim_type": r["claim_type"], "original_invoice_ref": None if pd.isna(r["original_invoice_ref"]) else r["original_invoice_ref"],
                   "remarks": None if pd.isna(r["remarks"]) else r["remarks"], "status": r["status"], "claim_value_inr": r["claim_value_inr"],
                   "_source": "expiry_claims.csv row %d" % int(r["source_row"])}
        raw_lines = [{"register": row}]

    seen_keys = set()
    for i, rl in enumerate(raw_lines, 1):
        line: Dict[str, Any] = {"line_no": i, "pre_stop": None, "notes": []}
        if "register" in rl:                                            # ---- register row
            g = rl["register"]
            line.update(claim_no=str(g.get("claim_no") or "").upper() or None, claim_date=str(g.get("claim_date"))[:10],
                        stockist_code=str(g.get("stockist_code") or "").upper() or None, cnf_code=g.get("cnf_code"),
                        sku_code=str(g.get("sku_code") or "").upper() or None, batch_no=str(g.get("batch_no") or "").upper() or None,
                        batch_clean=True, qty=float(g.get("qty_claimed") or 0) or None, unit="packs",
                        invoice_ref=R.normalise_invoice_no(g.get("original_invoice_ref")), stated_type=_norm_type(g.get("claim_type")),
                        approval_text=g.get("remarks"), source=g.get("_source", "pasted register row"), claim_value_inr=g.get("claim_value_inr"),
                        origin="register")
        else:                                                           # ---- email line
            sku, how = d.resolve_sku("%s %s" % (rl.get("product") or "", rl.get("source_line") or ""))
            stockist = meta.get("mailbox_stockist")
            line.update(claim_no=rl.get("claim_no"), claim_date=meta["received_date"], stockist_code=stockist,
                        cnf_code=d.stockist_cnf(stockist) if stockist else None, sku_code=sku,
                        batch_no=rl.get("batch_no"), batch_clean=rl.get("batch_clean", True), qty=rl.get("qty"), unit=rl.get("unit"),
                        invoice_ref=R.normalise_invoice_no(rl.get("invoice_ref")), stated_type=_norm_type(rl.get("claim_type")),
                        approval_text=rl.get("approval_text"), is_resend=bool(rl.get("is_resend")), source="%s line %d" % (meta.get("source", "email"), i),
                        origin="email")
            line["notes"].append("SKU read as %s by %s" % (sku, how) if sku else "SKU not identified (%s)" % how)
        # --- C1.3 standardise: boxes -> packs using the SKU pack size ------------------------------
        if line.get("unit") == "boxes" and line.get("qty"):
            packs = R.boxes_to_packs(line["qty"], d.pack_size(line["sku_code"]) if line.get("sku_code") else None)
            if packs is None:
                line["pre_stop"] = _stop("needs_person", "UNIT_UNCLEAR: boxes cannot be converted because the SKU pack size is unknown", "C1.3")
            else:
                line["notes"].append("%g boxes x pack size %d = %g packs" % (line["qty"], d.pack_size(line["sku_code"]), packs))
                line["qty"] = packs
        # --- C1.4 look up the batch: expiry ALWAYS comes from batch_master -------------------------
        b = d.batch_row(line.get("batch_no") or "")
        if b is not None:
            line["expiry"] = str(b["expiry_date"])[:10]
            line["mfg"] = str(b["mfg_date"])[:10]
            if line.get("sku_code") and b["sku_code"] != line["sku_code"]:
                line["notes"].append("batch belongs to %s, not %s: SKU taken from the batch master" % (b["sku_code"], line["sku_code"]))
            line["sku_code"] = b["sku_code"]
        elif line.get("batch_no") and not line["pre_stop"]:
            if line.get("batch_clean", True):
                line["pre_stop"] = _stop("needs_person", "BATCH_PREDATES_THE_DATA: batch %s is not in batch_master (batches older than Oct 2023 were archived), so it cannot be checked or rejected" % line["batch_no"], "C1.4")
            else:
                line["pre_stop"] = _stop("needs_person", "BATCH_FORMAT_UNCLEAR: %s is not a valid batch code (a letter sits where a digit should be)" % line["batch_no"], "C1.4")
        # --- repeated identical line inside the same email: never credit the same goods twice ----------
        key = (line.get("batch_no"), line.get("qty"), line.get("invoice_ref"))
        if key in seen_keys and line.get("batch_no"):
            line["dup_in_email"] = True
        seen_keys.add(key)
        out.append(line)

    if not out:    # C1.2 fail: nothing readable -> one synthetic line that stops: needs a person
        out = [{"line_no": 1, "notes": [], "pre_stop": _stop("needs_person", "UNREADABLE: no claim line could be read from the text", "C1.2")}]
    return {"lines": out, "line_index": 0, "line_results": [], **_log("clean_and_lookup: %d line(s) cleaned and looked up" % len(out))}


# ------------------------------------------------------------------------------------------------
# select_line
# ------------------------------------------------------------------------------------------------

def select_line(state: SankalpState) -> Dict[str, Any]:
    """Load ONE line into the working state. Every per-line field starts empty (state isolation)."""
    line = state["lines"][state["line_index"]]
    upd: Dict[str, Any] = {**clear_line_fields(), "claim": dict(line)}
    ev_rows = [ev("claim line source", line.get("source", "input"), "input")]
    if line.get("stockist_code"):
        # a register row names its own stockist; an email's stockist is only the mailbox rule's guess
        src = line["source"] if line.get("origin") == "register" else "mailbox rule (a hint, not proof of who sent it - M5)"
        ev_rows.append(ev("stockist", line["stockist_code"], src))
    for n in line.get("notes", []):
        ev_rows.append(ev("note", n, "clean_and_lookup"))
    upd["evidence"] = ev_rows
    if line.get("pre_stop"):
        upd["stop"] = line["pre_stop"]
    return {**upd, **_log("select_line: line %d of %d" % (state["line_index"] + 1, len(state["lines"])))}


# ------------------------------------------------------------------------------------------------
# eligibility_checks  C1.5 to C3.3
# ------------------------------------------------------------------------------------------------

def eligibility_checks(state: SankalpState) -> Dict[str, Any]:
    """C1.5, R20, C2.1, C2.1a, C2.2, C2.3, C3.0-C3.3 in order. The first STOP ends the checks for this line.
    Flags are collected and the checks continue."""
    if state.get("stop"):
        return {}
    d = get_data()
    c = dict(state["claim"])
    evd, flags, rr = list(state.get("evidence", [])), list(state.get("flags", [])), []

    # C1.5 - SKU, batch, expiry and quantity must be present (and we must know who is claiming: M4, M5)
    missing = [k for k, v in (("stockist (sender not identified)", c.get("stockist_code")), ("sku", c.get("sku_code")),
                              ("batch", c.get("batch_no")), ("expiry (batch master)", c.get("expiry")),
                              ("quantity", c.get("qty")))
               if v in (None, "", 0)]
    if missing:
        return {"missing_fields": missing, "rule_results": [{"rule": "C1.5", "passed": False, "detail": "missing: " + ", ".join(missing)}],
                "stop": _stop("needs_person", "MISSING_FIELDS: " + ", ".join(missing), "C1.5")}
    rr.append({"rule": "C1.5", "passed": True, "detail": "sku, batch, expiry and quantity present"})
    claim_date = R.to_date(c["claim_date"])
    expiry = R.to_date(c["expiry"])
    evd.append(ev("batch expiry (from batch master)", c["expiry"], "batch_master.csv, batch %s" % c["batch_no"]))
    evd.append(ev("claim date", c["claim_date"], "register claim_date / email received date"))

    # R20 - claim number format (flag, continue)
    r20 = R.validate_claim_number_format(c.get("claim_no"))
    if not r20["valid"]:
        flags.append(r20["flag"])
        rr.append({"rule": "R20", "passed": False, "detail": r20["flag"]})

    # C2.1 - claim type allowed?  saleable: reject; price drop: separate route; not stated: dates decide in C3.0
    stated = c.get("stated_type")
    if stated == R.SALEABLE:
        return {"evidence": evd, "flags": flags, "rule_results": rr + [{"rule": "C2.1", "passed": False, "detail": "saleable return"}],
                "stop": _stop("reject", "SALEABLE_RETURN: only non-saleable (near expiry, expired, breakage) returns are accepted (R1, Doc 2 5.1)", "C2.1")}
    if stated == R.PRICE_DROP:
        return {"evidence": evd, "flags": flags, "rule_results": rr + [{"rule": "C2.1", "passed": False, "detail": "price drop"}],
                "stop": _stop("separate_route", "PRICE_DROP: valid but handled on its own route (%d days with a batch-wise stock statement, R21)" % C.PRICE_DROP_DAYS, "C2.1")}
    rr.append({"rule": "C2.1", "passed": True, "detail": "claim type %s" % (stated or "not stated: dates decide")})

    # C2.1a - invoice: found / blank / quoted but not found
    inv = c.get("invoice_ref") or ""
    rows = d.invoice_rows(inv) if inv else d.sales.iloc[0:0]
    route = R.route_invoice_c21a(inv, len(rows) > 0)
    invoice_date = None
    if route == "QUOTED_NOT_FOUND_LOOKUP_PRIOR_CLAIMS_NEEDS_PERSON":
        prior = d.claims_for(c["stockist_code"], c["batch_no"])
        extra = (" Earlier claims on this stockist and batch: " + ", ".join(prior["claim_no"].astype(str).tolist()[:5])) if len(prior) else ""
        return {"evidence": evd, "flags": flags, "rule_results": rr + [{"rule": "C2.1a", "passed": False, "detail": route}],
                "stop": _stop("needs_person", "INVOICE_NOT_FOUND: %s is quoted but is not in primary_sales.%s" % (inv, extra), "C2.1a")}
    if route == "FOUND_TO_C22":
        invoice_date = R.to_date(rows["invoice_date"].iloc[0])
        evd.append(ev("invoice date", R.iso(invoice_date), "primary_sales.csv row %d" % int(rows["source_row"].iloc[0])))
        # C2.2 - claim C&F must equal the billing C&F
        billing_cnf = str(rows["cnf_code"].iloc[0])
        claim_cnf = c.get("cnf_code") or d.stockist_cnf(c["stockist_code"])
        if claim_cnf != billing_cnf:
            return {"evidence": evd, "flags": flags, "rule_results": rr + [{"rule": "C2.2", "passed": False, "detail": "%s vs %s" % (claim_cnf, billing_cnf)}],
                    "stop": _stop("reject", "WRONG_CNF: claim is at %s but the stock was billed by %s (R2, Doc 2 5.1)" % (claim_cnf, billing_cnf), "C2.2")}
        rr.append({"rule": "C2.2", "passed": True, "detail": "billing C&F %s" % billing_cnf})
        # C2.3 - claim must come from the invoiced stockist, for its own stock (R19)
        if str(rows["stockist_code"].iloc[0]) != c["stockist_code"]:
            return {"evidence": evd, "flags": flags, "rule_results": rr + [{"rule": "C2.3", "passed": False, "detail": "invoiced to %s" % rows["stockist_code"].iloc[0]}],
                    "stop": _stop("needs_person", "NOT_THE_INVOICED_STOCKIST: invoice %s was billed to %s, not %s (credit goes only to the invoiced stockist, R19)" % (
                        inv, rows["stockist_code"].iloc[0], c["stockist_code"]), "C2.3")}
        rr.append({"rule": "C2.3", "passed": True, "detail": "claim is from the invoiced stockist"})
    else:
        rr.append({"rule": "C2.1a", "passed": True, "detail": "no invoice quoted: C2.2 and C2.3 skipped, go to C3.0"})

    # a repeat is judged on its ORIGINAL claim's date (Neha ruling)
    eff_date = claim_date
    prior_all = d.claims_for(c["stockist_code"], c["batch_no"])
    prior = prior_all[(prior_all["claim_no"] != c.get("claim_no")) & (prior_all["claim_date"] <= pd.Timestamp(claim_date))]
    if len(prior):
        first = prior.sort_values("claim_date").iloc[0]
        eff_date = R.to_date(first["claim_date"])
        evd.append(ev("original claim date used for the window (resubmission)", R.iso(eff_date), "expiry_claims.csv row %d" % int(first["source_row"])))

    # C3.0 - which window? the STATED type is kept; if none is stated the dates decide
    ctype = stated or R.infer_type_from_dates(eff_date, expiry)
    if ctype is None and c.get("is_resend") and not len(prior):   # a resend whose original claim is unknown: a person decides (see below)
        return {"evidence": evd, "flags": flags, "rule_results": rr + [{"rule": "C3.0", "passed": False, "detail": "outside every window, resend"}],
                "stop": _stop("needs_person", "RESEND_ORIGINAL_NOT_FOUND: the email says it is a resend but no earlier claim on this stockist and batch is in the register, so the window cannot be judged on the original date", "C3.0")}
    if ctype is None:
        return {"evidence": evd, "flags": flags, "rule_results": rr + [{"rule": "C3.0", "passed": False, "detail": "outside every window"}],
                "stop": _stop("reject", "OUTSIDE_WINDOW: the claim date fits neither the near-expiry nor the expired window for expiry %s (R4, R5)" % c["expiry"], "C3.0")}
    w = R.window_check(ctype, eff_date, expiry, invoice_date)
    rr.append({"rule": w["rule"], "passed": w["outcome"] == "pass", "detail": w["reason"]})
    c["claim_type"] = ctype
    if c.get("is_resend") and not len(prior):
        # a RESEND we cannot link to its first claim: the window must be judged on the ORIGINAL date and the same goods must never
        # be credited twice (Neha ruling), so a reject on today's date would be unfair and an approve would be unsafe -> a person decides
        if w["outcome"] == "reject":
            return {"claim": c, "evidence": evd, "flags": flags, "rule_results": rr,
                    "stop": _stop("needs_person", "RESEND_ORIGINAL_NOT_FOUND: the email says it is a resend but no earlier claim on this stockist and batch is in the register, so the window cannot be judged on the original date", "C3.0")}
        flags.append("RESEND_ORIGINAL_NOT_FOUND")
    if w["outcome"] != "pass":
        return {"claim": c, "evidence": evd, "flags": flags, "rule_results": rr,
                "stop": _stop(w["outcome"], w["reason"], w["rule"])}
    return {"claim": c, "evidence": evd, "flags": flags, "rule_results": rr}


def route_after_eligibility(state: SankalpState) -> str:
    """Continue to proof_checks, or STOP straight to finish_line (the next claim line is still checked)."""
    return "finish_line" if state.get("stop") else "proof_checks"


# ------------------------------------------------------------------------------------------------
# proof_checks  C4.1 to C4.5 (run together)
# ------------------------------------------------------------------------------------------------

def proof_checks(state: SankalpState) -> Dict[str, Any]:
    """C4.1 invoice quoted? C4.2 invoice row matches? C4.3 no-invoice route, C4.4 quantity within supply, C4.5 earlier claim."""
    d = get_data()
    c = state["claim"]
    evd, flags, rr = list(state.get("evidence", [])), list(state.get("flags", [])), list(state.get("rule_results", []))
    stockist, batch, qty = c["stockist_code"], c["batch_no"], float(c["qty"])
    supplied = d.supplied_to(stockist, batch)
    supplied = supplied[supplied["sku_code"] == c["sku_code"]] if len(supplied) else supplied
    total_supplied = float(supplied["invoiced_qty"].sum() + supplied["free_qty"].sum()) if len(supplied) else 0.0
    inv = c.get("invoice_ref") or ""

    # C4.1 / C4.2 / C4.3
    if inv:                                                         # C4.1 yes -> C4.2
        rows = d.invoice_rows(inv)
        match = rows[(rows["stockist_code"] == stockist) & (rows["batch_no"] == batch) & (rows["sku_code"] == c["sku_code"])]
        if len(match):
            rr.append({"rule": "C4.2", "passed": True, "detail": "invoice row exists for this stockist, SKU and batch"})
            evd.append(ev("invoice row", inv, "primary_sales.csv row %d" % int(match["source_row"].iloc[0])))
        else:
            flags.append("INVOICE_ROW_MISMATCH")
            rr.append({"rule": "C4.2", "passed": False, "detail": "invoice %s has no row for this stockist, SKU and batch" % inv})
    else:                                                           # C4.1 no -> C4.3 the no-invoice route
        res = R.check_c43_no_invoice_approval(
            has_primary_sales_match=len(supplied) > 0, qty_within_invoiced=qty <= total_supplied,
            claim_date_iso=c["claim_date"], approval_text=c.get("approval_text"), claim_no=c.get("claim_no"),
            stockist_code=stockist, batch_no=batch, qty_claimed=qty)
        rr.append({"rule": "C4.3", "passed": res["passed"], "detail": res.get("flag") or res.get("reason")})
        if not res["passed"]:
            prior = d.claims_for(stockist, batch)
            prior = prior[prior["claim_no"] != c.get("claim_no")]
            extra = (" Earlier claims on this batch: " + ", ".join(prior["claim_no"].astype(str).tolist()[:5])) if len(prior) else ""
            return {"evidence": evd, "flags": flags, "rule_results": rr,
                    "stop": _stop("needs_person", "NO_INVOICE_NOT_APPROVED (%s): a no-invoice claim needs a supply match, a quantity within it, a claim date on or after %s and a written Area Manager approval naming the claim.%s" % (
                        res["reason"], C.NO_INVOICE_ROUTE_FROM.isoformat(), extra), "C4.3")}
        flags.append(res["flag"])

    # C4.4 - quantity <= packs invoiced to that stockist for the batch, free packs included (R13)
    evd.append(ev("packs supplied to this stockist for this batch (paid + free)", total_supplied,
                  "primary_sales.csv rows " + ",".join(str(int(x)) for x in supplied["source_row"].head(4)) if len(supplied) else "primary_sales.csv (no rows)"))
    if R.qty_within_supply(qty, total_supplied):
        rr.append({"rule": "C4.4", "passed": True, "detail": "%g claimed, %g supplied" % (qty, total_supplied)})
    else:
        flags.append("QTY_OVER_SUPPLY")
        rr.append({"rule": "C4.4", "passed": False, "detail": "%g claimed is more than the %g supplied" % (qty, total_supplied)})

    # C4.5 - earlier claim on the same stockist and batch (a different claim number, on or before this date)
    recs = [{"claim_no": r["claim_no"], "stockist_code": r["stockist_code"], "batch_no": r["batch_no"], "claim_date": str(r["claim_date"])[:10],
             "status": r["status"], "source_row": int(r["source_row"]), "qty": float(r["qty_claimed"])} for _, r in d.claims_for(stockist, batch).iterrows()]
    prior = R.check_c45_prior_claim(recs, c.get("claim_no"), stockist, batch, c["claim_date"])
    linked = None
    if prior["has_prior"]:
        linked = prior["linked_claim"]
        flags.append("DUPLICATE_OR_RESUBMISSION")
        first = next(r for r in recs if r["claim_no"] == linked)
        evd.append(ev("first claim on this stockist and batch (the repeat is held)", linked, "expiry_claims.csv row %d" % first["source_row"]))
        if prior["already_credited"]:
            flags.append("DOUBLE_CREDIT_FOR_REVERSAL")
        rr.append({"rule": "C4.5", "passed": False, "detail": "earlier claim %s dated %s" % (linked, prior["original_claim_date"])})
    else:
        rr.append({"rule": "C4.5", "passed": True, "detail": "no earlier claim on this stockist and batch"})
    if c.get("dup_in_email"):
        flags.append("DUPLICATE_LINE_IN_EMAIL")
        rr.append({"rule": "C4.5", "passed": False, "detail": "the same batch, quantity and invoice appear twice in this email"})
    return {"evidence": evd, "flags": flags, "rule_results": rr, "linked_claim": linked}


def route_after_proof(state: SankalpState) -> str:
    return "finish_line" if state.get("stop") else "value_claim"


# ------------------------------------------------------------------------------------------------
# value_claim, attach_supply  C5.1, C5.2
# ------------------------------------------------------------------------------------------------

def value_claim(state: SankalpState) -> Dict[str, Any]:
    """C5.1 - value = quantity x the PTS in force on the claim date (R17). If no price can be found: flag, a person decides (Q2)."""
    d = get_data()
    c = state["claim"]
    evd, flags, rr = list(state["evidence"]), list(state["flags"]), list(state["rule_results"])
    p = d.pts_on(c["sku_code"], pd.Timestamp(c["claim_date"]))
    if p is None:
        flags.append("PRICE_UNCLEAR")
        rr.append({"rule": "C5.1", "passed": False, "detail": "no PTS found on or before the claim date"})
        return {"flags": flags, "rule_results": rr}
    value = R.claim_value(float(c["qty"]), p[0])
    evd.append(ev("PTS in force on the claim date", p[0], p[1]))
    evd.append(ev("claim value (qty x PTS)", value, "computed in code"))
    rr.append({"rule": "C5.1", "passed": True, "detail": "%g x %g = %g" % (c["qty"], p[0], value)})
    return {"value_inr": value, "evidence": evd, "rule_results": rr}


def attach_supply(state: SankalpState) -> Dict[str, Any]:
    """C5.2 - the credit note must reference the ORIGINAL supply row (R18). No supply row: flag."""
    d = get_data()
    c = state["claim"]
    evd, flags, rr = list(state["evidence"]), list(state["flags"]), list(state["rule_results"])
    rows = d.invoice_rows(c["invoice_ref"]) if c.get("invoice_ref") else d.supplied_to(c["stockist_code"], c["batch_no"])
    rows = rows[(rows["batch_no"] == c["batch_no"])] if len(rows) else rows
    if len(rows):
        evd.append(ev("original supply row the credit note will reference", str(rows["invoice_no"].iloc[0]), "primary_sales.csv row %d" % int(rows["source_row"].iloc[0])))
        rr.append({"rule": "C5.2", "passed": True, "detail": "supply row attached"})
    else:
        flags.append("NO_SUPPLY_ROW")
        rr.append({"rule": "C5.2", "passed": False, "detail": "no supply row found"})
    return {"evidence": evd, "flags": flags, "rule_results": rr}


# ------------------------------------------------------------------------------------------------
# finish_line  C6.1, then loop
# ------------------------------------------------------------------------------------------------

def finish_line(state: SankalpState) -> Dict[str, Any]:
    """C6.1 - no flags and no stop -> recommend approve; otherwise needs a person, or the stop's own outcome (reject, separate route).
    Adds claim age (SHOWN only), saves the result into line_results and CLEARS the working fields."""
    c = state.get("claim", {})
    stop, flags = state.get("stop"), list(state.get("flags", []))
    if stop:
        decision, reason, reasons = stop["outcome"], "Stopped at %s: %s" % (stop["rule"], stop["reason"]), [stop["reason"].split(":")[0]]
    elif flags:
        decision, reason, reasons = "needs_person", "Flags raised: %s. A person must look at them." % ", ".join(flags), flags
    else:
        decision, reason, reasons = "approve", "Every check passed (C1.5 to C5.2): recommend approve. A named person decides.", []
    age = None
    if c.get("claim_no") and c.get("source", "").startswith("expiry_claims"):
        d = get_data()
        r = d.claim_by_no(c["claim_no"])
        if r is not None:
            age = R.credit_note_age_days(r["claim_date"], r["credit_note_date"], C.AS_OF_DATE)
    result = {"line_no": c.get("line_no", state.get("line_index", 0) + 1), "decision": decision, "reason": reason, "reasons": reasons,
              "flags": flags, "stop": stop, "linked_claim": state.get("linked_claim"), "value_inr": state.get("value_inr"),
              "claim": {k: v for k, v in c.items() if k not in ("pre_stop",)}, "evidence": state.get("evidence", []),
              "rule_results": state.get("rule_results", []), "owner": C.OWNERS["claim"], "age": age}
    return {"line_results": [result], "line_index": state.get("line_index", 0) + 1, **clear_line_fields(),
            **_log("finish_line: line %s -> %s" % (result["line_no"], decision))}


def more_lines(state: SankalpState) -> str:
    """Route more_lines: back to select_line for the next claim line, or on to the shared finish once every line is saved."""
    return "select_line" if state.get("line_index", 0) < len(state.get("lines", [])) else "draft_explanation"
