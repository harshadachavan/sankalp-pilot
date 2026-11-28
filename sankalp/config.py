"""config.py - EVERY policy number and setting lives here, with its source, and nowhere else.

Rule of the project (Build Guide p.3, Final Agent Design "Policy numbers for config.py"):
  * No policy number may appear inside a prompt or inside a node. Code imports it from here.
  * Values marked "ruling" come from stakeholder decisions (GitHub Discussion #58), not from
    the policy documents. Values marked "assumption" are logged in docs/decision_log.md.
"""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

# ----------------------------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    """Read KEY=VALUE lines from a local .env file into the environment (only keys that are not already set).
    This is how OPENROUTER_API_KEY reaches the pilot on your own machine. On Vercel the key is set as an environment variable instead."""
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if v.strip():
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()
# The cleaned CSV extracts (from sankalp_tests_and_cleaned_datasets.zip). The pilot is READ ONLY.
DATA_DIR = Path(os.environ.get("SANKALP_DATA_DIR", ROOT / "cleaned_data"))

# ----------------------------------------------------------------------------------------------
# Claims policy numbers (CO-POL-014 v4.2 = "Doc 2")
# ----------------------------------------------------------------------------------------------
NE_WINDOW_DAYS = 90               # Doc 2 5.2  : near expiry window = expiry-90d .. expiry
EXPIRED_WINDOW_DAYS = 90          # Doc 2 5.2  : expired window    = expiry .. expiry+90d
OLD_EXPIRED_WINDOW_DAYS = 180     # Doc 2 revision history v4.0 : limit before the cut-over date
OLD_LIMIT_UNTIL = date(2024, 4, 1)  # claims dated BEFORE this get the 180 day expired window
TRANSIT_CLAIM_DAYS = 7            # Doc 2 5.2  : breakage / short supply must be raised within 7d of invoice
NO_INVOICE_ROUTE_FROM = date(2025, 4, 1)  # Doc 2 5.4 v4.2 : no-invoice claims allowed from this date
PRICE_DROP_DAYS = 30              # R21 : a price-drop claim goes on its own route, within 30 days, with a batch-wise stock statement
CREDIT_NOTE_DAYS = 30             # Doc 2 5.6  : credit note due within 30 days of the claim
VERIFY_WORKING_DAYS = 10          # Doc 2 5.6  : physical verification within 10 working days
CNF_VERIFY_TARGET = 0.95          # Doc 3 Sch. 4 : 95% verified on time (info only, never auto deducted)

# ----------------------------------------------------------------------------------------------
# Stock / shelf-life numbers (Doc 2 section 7, Doc 3 Sch. 2)
# ----------------------------------------------------------------------------------------------
MIN_RSL = 0.60                    # Doc 2 7.1 : billing needs >= 60% remaining shelf life
BLOCK_DAYS = 60                   # Doc 2 7.1, 7.2 : < 60 days to expiry is blocked
EARLY_WARNING_RSL = 0.70          # ruling (Kavita, Subhajit) : weekly warning when RSL < 70%
EXCESS_COVER_MONTHS = 2.0         # Doc 3 Sch. 2 2.2; ruling (Kavita) : > 2.0 months of normal cover = excess
TOP_UP_MONTHS = 2                 # Doc 3 Sch. 2 2.2 : top up to 2 months of allocated volume
MAX_SHIPMENT_MONTHS = 1.2         # Doc 3 Sch. 2 2.2 : one shipment <= 1.2 months
CDC_RETURN_TRANSIT_DAYS = 14      # Doc 3 Sch. 2 2.5 (10 to 14 days); ruling
CDC_RETURN_MIN_VALUE_INR = 500_000  # ruling (Kavita) : SKU worth >= INR 5 lakh
SHARE_SMOOTHING_MONTHS = 6        # ruling (Vaishali) : shares reset quarterly from 6-month smoothed orders
DAYS_PER_MONTH = 30.4             # assumption, logged
DISPATCH_LOOKBACK_MONTHS = 3      # assumption, logged : the stock branch (outward, unmet orders, dispatch checks) uses the last N months of invoices
FEFO_SKIP_GAP_DAYS = 60           # assumption, logged : "newer batch" means expiring > 60 days later than the held one
ALLOCATION_BASE_FROM = date(2024, 4, 1)    # D3.1 : starting shares come from FY25 dispatches (1 Apr 2024 ...
ALLOCATION_BASE_TO = date(2025, 3, 31)     #        ... to 31 Mar 2025), labelled INFERRED
MONTHLY_SNAPSHOTS_FROM = date(2026, 4, 30) # data fact, logged : the stock snapshot is monthly from this month-end (FEFO check uses only these)
HOOGHLY_CNF = "CF-E01"            # Final Design D5 : Hooghly gets a manual oldest-expiry pick list until WMS Phase 2

# ----------------------------------------------------------------------------------------------
# Scheme numbers (Doc 2 Annex B, 4.3, 4.4, 4.5)
# ----------------------------------------------------------------------------------------------
SCHEME_MIN_ORDER_MULTIPLE = 1.5   # Doc 2 Annex B : paid packs >= 1.5 x average monthly purchases
SCHEME_LOOKBACK_MONTHS = 3        # Doc 2 Annex B : average over the 3 prior non-scheme months
STOCKIST_STOCK_CAP_MONTHS = 2.5   # Doc 2 4.5 : no scheme if stockist stock is above 2.5 months
FREE_GOODS_CAP = 0.03             # Doc 2 4.4 : free goods <= 3% of quarter primary sales at PTS
SCHEME_WINDOW_FROM_DAY = 22       # Doc 2 Annex B : scheme window starts on the 22nd of the quarter's last month

# ----------------------------------------------------------------------------------------------
# Shared finish / model settings
# ----------------------------------------------------------------------------------------------
MAX_EXPLANATION_RETRIES = 1       # design : redraft once, then the fixed template
TOP_N_EXPLAINED = 10              # assumption, logged (Change 11 - number not agreed yet): stock/scheme items explained
TOP_N_ROWS_SHOWN = 25             # how many table rows the screen shows per list (full counts always shown)
AS_OF_DATE = date(2026, 9, 30)    # the extracts end here; "today" for ages and cover (assumption, logged)
RECURSION_LIMIT = 400             # LangGraph loop safety (one claim line uses about 8 steps)

# Input gate (assumption, logged): pasted claim text is checked in code BEFORE any model call. An email id, a claim number
# and a JSON register row are exact formats and skip the gate. The 30 real emails in claim_emails.csv are 38 to 368
# characters, so these limits stop "hi" and a runaway paste without touching a real email.
MIN_TEXT_CHARS = 15               # shorter pasted text is a plain error: "hi", "test", "ok thanks"
MAX_TEXT_CHARS = 5000             # longer pasted text is a plain error: paste one email at a time
# Results that code alone settles (nothing was checked, so the model has nothing to explain): the fixed template is used.
NO_MODEL_REASONS = ("NOT_A_CLAIM", "EMAIL_NOT_FOUND", "CLAIM_NOT_FOUND")

# Model. The model only (1) reads an email into fields and (2) explains finished results.
# It never decides, and it can never change a rule result (see sankalp/verify.py).
# Reached through OpenRouter. Use any model id from https://openrouter.ai/models (default is a small, cheap one).
# SANKALP_MODEL wins; MODEL is also read because the Build and Deploy Guide (step 4) names the Vercel variable MODEL.
MODEL_NAME = os.environ.get("SANKALP_MODEL") or os.environ.get("MODEL") or "openai/gpt-4o-mini"
OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
MAX_OUTPUT_TOKENS = 1200
# One request makes at most MAX_MODEL_CALLS: read the email once, explain once, and MAX_EXPLANATION_RETRIES redrafts
# (tests/test_llm.py counts them on a real run). Each call is cut off after MODEL_TIMEOUT_SECONDS of wall-clock time, so
# 3 x 25 s = 75 s stays inside maxDuration = 90 in vercel.json and a slow model falls back to the offline path, not a 504.
MAX_MODEL_CALLS = 2 + MAX_EXPLANATION_RETRIES
MODEL_TIMEOUT_SECONDS = 25
# LLM_MODE: "auto" = use the model when OPENROUTER_API_KEY is set, else the offline fallback.
#           "offline" = never call a model (used by tests, so they are free and repeatable).
LLM_MODE = os.environ.get("SANKALP_LLM_MODE", "auto")
# Prices are NOT hard coded because they change: set them from your provider's price page to get rupees.
INPUT_PRICE_USD_PER_MTOK = float(os.environ.get("SANKALP_IN_PRICE", "0") or 0)
OUTPUT_PRICE_USD_PER_MTOK = float(os.environ.get("SANKALP_OUT_PRICE", "0") or 0)
USD_TO_INR = float(os.environ.get("SANKALP_USD_INR", "0") or 0)

# ----------------------------------------------------------------------------------------------
# Owners (named people decide; the pilot only recommends) - Final Agent Design owners table
# ----------------------------------------------------------------------------------------------
OWNERS = {
    "claim": "Neha Bansal's claims team (Finance raises the credit note in SAP after the C&F confirms stock)",
    "track": "Neha Bansal's claims team, Kavita Rao, and the CFO's monthly view",
    "stock": "Vaishali Kapoor (allocation), Subhajit Banerjee then Kavita Rao (CDC returns, FEFO), CFO Rohan Mehta (write-offs)",
    "scheme": "The RSMs and Arjun Sethi (warn only, never block)",
}

# The four screen tasks (route_task). The screen button sets the task, an unknown task is an error.
TASKS = ("claim", "track", "stock", "scheme")
