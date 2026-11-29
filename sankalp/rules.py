"""rules.py - PURE rule functions. No pandas, no model, no I/O: plain inputs in, a plain answer out.

Why this file exists: every rule that has a number in it must be plain Python with a test next to it (Build Guide
L2, "A2 split: code does every rule, number, join, date window and route"). The graph nodes call these
functions; tests/test_rules.py proves each one. Numbers come only from config.py.

Function names that match the supplied test pack (tests/test_sankalp_suite.py) keep the same inputs/outputs.
Dates are ISO strings 'YYYY-MM-DD' so they compare correctly as text.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

from . import config as C

# ------------------------------------------------------------------------------------------------
# small date helpers
# ------------------------------------------------------------------------------------------------

def to_date(x: Any) -> Optional[date]:
    """Accept date / datetime / pandas Timestamp / ISO string and return a date (None if blank)."""
    if x is None or x == "" or str(x) in ("NaT", "nan", "NaN", "None"):   # blanks and pandas NaT/NaN
        return None
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    if hasattr(x, "to_pydatetime"):
        return x.to_pydatetime().date()
    return datetime.strptime(str(x)[:10], "%Y-%m-%d").date()


def iso(x: Any) -> str:
    d = to_date(x)
    return d.isoformat() if d else ""


# ------------------------------------------------------------------------------------------------
# Stage 1 - get the claim ready
# ------------------------------------------------------------------------------------------------

def check_pasted_text(text: str) -> Optional[str]:
    """Input gate - pasted claim text must be long enough to hold a claim and short enough to be one email.
    Returns the plain error to show, or None when the text may go on. Code only: no model call is spent on "hi"."""
    n = len((text or "").strip())
    if n < C.MIN_TEXT_CHARS:
        return ("Too short to be a claim (%d characters, at least %d needed). Paste the stockist's email, an email id "
                "(EML-022), a claim number (CLM-2607-02627) or a register row." % (n, C.MIN_TEXT_CHARS))
    if n > C.MAX_TEXT_CHARS:
        return "Too long for one email (%d characters, at most %d). Paste one email at a time." % (n, C.MAX_TEXT_CHARS)
    return None


def validate_claim_number_format(claim_no: Optional[str]) -> Dict[str, Any]:
    """R20 - if a claim number is quoted it must be CLM-yymm-nnnnn with month 01..12. Blank is fine."""
    if claim_no is None or str(claim_no).strip() == "" or str(claim_no).strip().upper() == "NAN":
        return {"valid": True, "flag": None}
    m = re.match(r"^CLM-(\d{2})(\d{2})-(\d{5})$", str(claim_no).strip().upper())
    if not m:
        return {"valid": False, "flag": "INVALID_CLM_FORMAT"}
    if not (1 <= int(m.group(2)) <= 12):
        return {"valid": False, "flag": "INVALID_CLM_MONTH"}
    return {"valid": True, "flag": None}


def normalise_invoice_no(text: Optional[str]) -> str:
    """C1.3 - invoice numbers arrive as INV/S02/2510/053444 or INV-S02-2510-053444: store one standard form."""
    t = (text or "").strip().upper()
    if t in ("", "NAN", "NONE"):
        return ""
    return re.sub(r"^INV[-/ ]", "INV/", t).replace("-", "/") if t.startswith("INV") else t


def normalise_cnf_code(text: Optional[str]) -> str:
    """C1.3 - C&F codes arrive as CF-E01 or, in 165 stock snapshot rows, CFE01 (hyphen dropped). Store one standard form.
    Only the exact 'CF + region letter + 2 digits' shape is rewritten; anything else is left as written (never guessed)."""
    t = (text or "").strip().upper()
    m = re.fullmatch(r"CF-?([NSEW]\d{2})", t)
    return "CF-%s" % m.group(1) if m else t


def boxes_to_packs(boxes: float, pack_size: Optional[int]) -> Optional[float]:
    """C1.3 - boxes -> packs using the SKU master pack size. No pack number = None (a person decides)."""
    if pack_size is None:
        return None
    return boxes * pack_size


def route_invoice_c21a(invoice_ref: Optional[str], found_in_sales: bool) -> str:
    """C2.1a - 3-way routing for the invoice: blank / quoted and found / quoted but not found."""
    has_inv = invoice_ref is not None and str(invoice_ref).strip() != "" and str(invoice_ref).strip().upper() != "NAN"
    if not has_inv:
        return "BLANK_SKIP_C22_C23_TO_C30"
    if found_in_sales:
        return "FOUND_TO_C22"
    return "QUOTED_NOT_FOUND_LOOKUP_PRIOR_CLAIMS_NEEDS_PERSON"


# ------------------------------------------------------------------------------------------------
# Stage 2/3 - eligibility and the claim window
# ------------------------------------------------------------------------------------------------
NE, EXPIRED, BED, SHORT, LBE, SALEABLE, PRICE_DROP = "NE", "EXPIRED", "BED", "SHORT", "LBE", "SALEABLE", "PRICE_DROP"
ALLOWED_TYPES = (NE, EXPIRED, BED, SHORT, LBE)  # C2.1 / R1: allowed claim types

_LABELS = [  # order matters: first match wins
    (PRICE_DROP, r"price[- ]?drop|price difference|price revision"),
    (SALEABLE, r"saleable|resale|good stock|fast moving"),
    (SHORT, r"short supply|short[- ]received|shortage"),
    (BED, r"breakage|broken|damag|\bbed\b"),
    (LBE, r"\blbe\b"),
    (EXPIRED, r"\bexpired\b"),
    (NE, r"near[- ]?expiry|\bne\b|expiring|close to expiry"),
]


def classify_label(text: Optional[str]) -> Optional[str]:
    """Map the claim type a stockist STATED (or the register label) to one of our codes. None = not stated."""
    t = (text or "").lower()
    for code, pattern in _LABELS:
        if re.search(pattern, t):
            return code
    return None


def in_ne_window(claim: date, expiry: date) -> bool:
    return expiry - timedelta(days=C.NE_WINDOW_DAYS) <= claim <= expiry


def expired_limit_days(claim_date_iso: str) -> int:
    """R6 - claims dated before 1 Apr 2024 had a 180 day expired window, from 1 Apr 2024 it is 90 days."""
    return C.OLD_EXPIRED_WINDOW_DAYS if claim_date_iso < C.OLD_LIMIT_UNTIL.isoformat() else C.EXPIRED_WINDOW_DAYS


def evaluate_expired_window_r6(claim_date_iso: str, expiry_date_iso: str) -> int:
    """Compat with the supplied tests: the number of days after expiry an Expired claim is still accepted."""
    return expired_limit_days(claim_date_iso)


def in_expired_window(claim: date, expiry: date) -> bool:
    return expiry <= claim <= expiry + timedelta(days=expired_limit_days(claim.isoformat()))


def infer_type_from_dates(claim: date, expiry: date) -> Optional[str]:
    """C3.0 - when the label is missing the dates decide. The expiry day itself fits both windows (Q7): NE wins."""
    if in_ne_window(claim, expiry):
        return NE
    if in_expired_window(claim, expiry):
        return EXPIRED
    return None


def window_check(claim_type: Optional[str], claim_date: date, expiry: date, invoice_date: Optional[date]) -> Dict[str, Any]:
    """C3.1 / C3.2 / C3.3 - is the claim inside its window?  Returns {outcome: pass|reject|needs_person, rule, reason}.

    Change 8: the STATED type is kept. If the dates fit the other window it is a type mismatch (needs a person),
    if they fit neither window the claim is rejected."""
    if claim_type in (NE, LBE):                                   # C3.1 (LBE is settled on NE terms, R3)
        if in_ne_window(claim_date, expiry):
            return {"outcome": "pass", "rule": "C3.1", "reason": "inside the near-expiry window"}
        if in_expired_window(claim_date, expiry):
            return {"outcome": "needs_person", "rule": "C3.1", "reason": "TYPE_MISMATCH: labelled near expiry, dates fit the Expired window"}
        return {"outcome": "reject", "rule": "C3.1", "reason": "OUTSIDE_WINDOW: not within %d days before expiry" % C.NE_WINDOW_DAYS}
    if claim_type == EXPIRED:                                     # C3.2
        if in_expired_window(claim_date, expiry):
            return {"outcome": "pass", "rule": "C3.2", "reason": "inside the expired window (%d days)" % expired_limit_days(claim_date.isoformat())}
        if in_ne_window(claim_date, expiry):
            return {"outcome": "needs_person", "rule": "C3.2", "reason": "TYPE_MISMATCH: labelled expired, dates fit the near-expiry window"}
        return {"outcome": "reject", "rule": "C3.2", "reason": "OUTSIDE_WINDOW: more than %d days after expiry" % expired_limit_days(claim_date.isoformat())}
    if claim_type in (BED, SHORT):                                # C3.3
        if invoice_date is None:
            return {"outcome": "needs_person", "rule": "C3.3", "reason": "NO_INVOICE_DATE: the %d day window cannot be measured" % C.TRANSIT_CLAIM_DAYS}
        if claim_date <= invoice_date + timedelta(days=C.TRANSIT_CLAIM_DAYS):
            return {"outcome": "pass", "rule": "C3.3", "reason": "raised within %d days of the invoice" % C.TRANSIT_CLAIM_DAYS}
        return {"outcome": "reject", "rule": "C3.3", "reason": "LATE: raised more than %d days after the invoice" % C.TRANSIT_CLAIM_DAYS}
    return {"outcome": "needs_person", "rule": "C3.0", "reason": "UNCLEAR_TYPE"}


def evaluate_type_label_c30_c32(claimed_type: str, date_inferred_type: str, days_diff_from_expiry: int) -> Dict[str, Any]:
    """Compat with the supplied tests (Change 8)."""
    if claimed_type == date_inferred_type:
        return {"decision": "CONTINUE", "flag": None}
    if abs(days_diff_from_expiry) <= C.NE_WINDOW_DAYS:          # the flag name keeps "90D" because the supplied test pack expects it
        return {"decision": "NEEDS_PERSON", "flag": "TYPE_MISMATCH_WITHIN_90D"}
    return {"decision": "RECOMMEND_REJECT", "flag": "OUTSIDE_90D_WINDOW"}


# ------------------------------------------------------------------------------------------------
# Stage 4 - proof
# ------------------------------------------------------------------------------------------------

def check_c43_no_invoice_approval(
    has_primary_sales_match: bool,
    qty_within_invoiced: bool,
    claim_date_iso: str,
    approval_text: Optional[str],
    claim_no: Optional[str] = None,
    stockist_code: Optional[str] = None,
    batch_no: Optional[str] = None,
    qty_claimed: Optional[float] = None,
) -> Dict[str, Any]:
    """C4.3 - a claim with no invoice passes only if ALL of: primary_sales shows the batch invoiced to the stockist,
    the quantity is within it, the claim is on/after 1 Apr 2025, and a written Area Manager approval names
    the claim (or the stockist + batch + quantity). A bare 'Approved.' is not enough (Neha ruling)."""
    if not has_primary_sales_match or not qty_within_invoiced:
        return {"passed": False, "outcome": "NEEDS_PERSON", "reason": "NO_PRIMARY_SUPPLY_MATCH"}
    if claim_date_iso < C.NO_INVOICE_ROUTE_FROM.isoformat():
        return {"passed": False, "outcome": "NEEDS_PERSON", "reason": "PRE_2025_04_01_NO_INVOICE"}
    txt = (approval_text or "").strip()
    if not txt or txt.lower() in {"approved", "approved.", "ok"}:
        return {"passed": False, "outcome": "NEEDS_PERSON", "reason": "BARE_OR_MISSING_AM_APPROVAL"}
    cites_claim = bool(claim_no and claim_no.upper() in txt.upper())
    cites_details = bool(
        stockist_code and batch_no and qty_claimed is not None
        and stockist_code.upper() in txt.upper() and batch_no.upper() in txt.upper() and str(int(qty_claimed)) in txt
    )
    if cites_claim or cites_details:
        return {"passed": True, "outcome": "FLAG_AND_CONTINUE", "flag": "NO_INVOICE_AM_APPROVED"}
    return {"passed": False, "outcome": "NEEDS_PERSON", "reason": "APPROVAL_DOES_NOT_SPECIFY_CLAIM_OR_DETAILS"}


def check_c45_prior_claim(records: List[Dict[str, Any]], current_claim_no: Optional[str], stockist_code: str,
                          batch_no: str, claim_date_iso: str) -> Dict[str, Any]:
    """C4.5 - an earlier claim on the same stockist and batch (a DIFFERENT claim number, dated on or before).
    The claim never matches itself. The first claim is linked, the repeat is held, and if the first one was
    already credited a double credit is flagged for reversal (Neha ruling)."""
    matches = [
        r for r in records
        if r.get("claim_no") != current_claim_no
        and r.get("stockist_code") == stockist_code
        and r.get("batch_no") == batch_no
        and r.get("claim_date", "") <= claim_date_iso
    ]
    if not matches:
        return {"has_prior": False, "linked_claims": [], "decision": "CONTINUE"}
    earliest = sorted(matches, key=lambda x: x.get("claim_date", ""))[0]
    credited = [m for m in matches if str(m.get("status", "")).lower() == "credited"]
    return {
        "has_prior": True,
        "linked_claim": earliest.get("claim_no"),
        "original_claim_date": earliest.get("claim_date"),
        "linked_claims": [m.get("claim_no") for m in matches],
        "already_credited": bool(credited),
        "decision": "NEEDS_PERSON",
        "flag": "DUPLICATE_OR_RESUBMISSION",
    }


def qty_within_supply(qty_claimed: float, packs_supplied: float) -> bool:
    """C4.4 / R13 - claimed quantity must not exceed packs invoiced to that stockist for the batch, free packs included."""
    return qty_claimed <= packs_supplied


def claim_value(qty: float, pts: float) -> float:
    """C5.1 / R17 - claim value = quantity x PTS in force on the claim date."""
    return round(qty * pts, 2)


# ------------------------------------------------------------------------------------------------
# Tracking
# ------------------------------------------------------------------------------------------------

def credit_note_age_days(claim_date: Any, credit_note_date: Any, as_of: date) -> Dict[str, Any]:
    """R16 - days from claim_date to credit_note_date, or to today when still pending. Late = over 30 days.
    Late credit notes are SHOWN, never counted as a flag (a clean slow claim is still approved)."""
    cd = to_date(claim_date)
    end = to_date(credit_note_date) or as_of
    days = (end - cd).days if cd else None
    return {"days": days, "late": bool(days is not None and days > C.CREDIT_NOTE_DAYS), "pending": to_date(credit_note_date) is None}


# ------------------------------------------------------------------------------------------------
# Stock / shelf life
# ------------------------------------------------------------------------------------------------

def days_to_expiry(expiry: Any, on: Any) -> int:
    return (to_date(expiry) - to_date(on)).days


def rsl_fraction(expiry: Any, mfg: Any, on: Any) -> float:
    """RSL = days left / days from manufacture to expiry (assumption Q6: use batch dates, not the SKU master life)."""
    life = (to_date(expiry) - to_date(mfg)).days
    return days_to_expiry(expiry, on) / life if life > 0 else 0.0


def batch_status(days_left: int, rsl: float) -> str:
    """D4.2 / D4.3 / early warning. blocked < 60 days; at_risk < 60% RSL; early_warning 60% to < 70%; else ok."""
    if days_left < C.BLOCK_DAYS:
        return "blocked"
    if rsl < C.MIN_RSL:
        return "at_risk"
    if rsl < C.EARLY_WARNING_RSL:
        return "early_warning"
    return "ok"


def evaluate_cdc_return_eligibility(cover_months: float, post_transit_rsl_pct: float, sku_batch_value_inr: float) -> Dict[str, Any]:
    """CDC return needs: excess cover (> 2.0 months), >= 60% RSL AFTER 14 days in transit, SKU worth >= INR 5 lakh.
    Direct C&F to C&F transfer is never allowed (S7)."""
    eligible = (cover_months > C.EXCESS_COVER_MONTHS) and (post_transit_rsl_pct >= C.MIN_RSL * 100.0) \
        and (sku_batch_value_inr >= C.CDC_RETURN_MIN_VALUE_INR)
    return {"eligible_for_cdc_return": eligible, "no_direct_cnf_to_cnf_transfer": True, "transit_days": C.CDC_RETURN_TRANSIT_DAYS}


# ------------------------------------------------------------------------------------------------
# Scheme
# ------------------------------------------------------------------------------------------------

def scheme_window_ok(invoice_date: date) -> bool:
    """K2 - a scheme line is expected between the 22nd and month-end of the quarter's LAST month. Outside = note only."""
    quarter_last_month = invoice_date.month in (3, 6, 9, 12)
    return quarter_last_month and invoice_date.day >= C.SCHEME_WINDOW_FROM_DAY


def scheme_minimum_check(invoice_paid: float, window_paid: float, avg_monthly_paid: float) -> Dict[str, Any]:
    """K3 - paid packs >= 1.5 x the stockist's average monthly paid purchases (3 prior non-scheme months). Free excluded.
    If the single invoice is below the minimum but the whole scheme window is above it, which count applies is
    not defined -> needs a person."""
    minimum = C.SCHEME_MIN_ORDER_MULTIPLE * avg_monthly_paid
    if avg_monthly_paid <= 0:
        return {"status": "no_history", "minimum": 0.0}
    if invoice_paid >= minimum:
        return {"status": "ok", "minimum": round(minimum, 1)}
    if window_paid >= minimum:
        return {"status": "unclear", "minimum": round(minimum, 1)}
    return {"status": "below", "minimum": round(minimum, 1)}


def evaluate_scheme_k6_portfolio_cap(quarterly_free_goods_pts_inr: float, quarterly_primary_sales_pts_inr: float) -> Dict[str, Any]:
    """K6 - across the WHOLE portfolio each quarter: free goods at PTS <= 3% of primary sales at PTS. Above = flag, CFO co-sign."""
    if quarterly_primary_sales_pts_inr <= 0:
        return {"pct": 0.0, "exceeds_3pct": False, "requires_cfo_cosign": False}
    pct = quarterly_free_goods_pts_inr / quarterly_primary_sales_pts_inr * 100.0
    over = pct > C.FREE_GOODS_CAP * 100.0
    return {"pct": round(pct, 4), "exceeds_3pct": over, "requires_cfo_cosign": over}
