"""data.py - loads the cleaned CSV extracts ONCE and gives fast lookups (read only, never writes).

Why this file exists: the rules need exact facts (batch expiry, what was invoiced, earlier claims).
Facts come from here, never from the model. Every lookup also returns the file and CSV row it came from,
because the pilot may not show a number without its source (G5).

`source_row` in the cleaned files is the row number in the ORIGINAL client file (header = row 1), so evidence
cites the original file name, e.g. "primary_sales.csv row 36314".
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from . import config
from . import rules as R


def ev(fact: str, value: Any, source: str) -> Dict[str, Any]:
    """Build one evidence row: a fact, its value and where it came from (file+row or policy clause)."""
    if hasattr(value, "item"):          # numpy scalar -> python
        value = value.item()
    return {"fact": fact, "value": value, "source": source}


def _read(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(config.DATA_DIR / name, **kw)


class Data:
    """All extracts in memory plus the indexes the rules need."""

    def __init__(self) -> None:
        # ---- masters --------------------------------------------------------------------------
        self.sku = _read("sku_master_clean.csv").set_index("sku_code", drop=False)
        self.batch = _read("batch_master_clean.csv", parse_dates=["mfg_date", "expiry_date"])
        self.batch["batch_no"] = self.batch["batch_no"].astype(str).str.strip().str.upper()
        self.batch = self.batch.drop_duplicates("batch_no").set_index("batch_no", drop=False)
        self.stockist = _read("stockist_master_clean.csv").set_index("stockist_code", drop=False)
        # ---- transactions -----------------------------------------------------------------------
        self.claims = _read("expiry_claims_clean.csv", parse_dates=["claim_date", "credit_note_date"])
        self.sales = _read("primary_sales_clean.csv", parse_dates=["invoice_date"])
        self.snapshot = _read("cnf_stock_snapshot_clean.csv", parse_dates=["snapshot_date", "expiry_date"])
        self.emails = _read("claim_emails_clean.csv")
        for df in (self.claims, self.sales, self.snapshot):
            for col in ("batch_no", "stockist_code", "sku_code", "cnf_code"):
                if col in df.columns:
                    df[col] = df[col].astype("string").str.strip().str.upper()
        # one form for every C&F code: the stock snapshot writes CFE01 for CF-E01 in 165 rows (the cnf_city column agrees),
        # which made a 7th "C&F" whose stock matched no sales. Rewritten here, on load; the supplied CSV is not edited.
        for df in (self.claims, self.sales, self.snapshot, self.stockist):
            df["cnf_code"] = df["cnf_code"].map(lambda x: R.normalise_cnf_code(x) if isinstance(x, str) else x).astype("string")
        self.claims["claim_no"] = self.claims["claim_no"].astype("string").str.strip().str.upper()
        self.sales["invoice_no"] = self.sales["invoice_no"].astype("string").str.strip().str.upper()
        self.claims["original_invoice_ref"] = self.claims["original_invoice_ref"].astype("string").str.strip().str.upper()
        # ---- indexes (built once) ---------------------------------------------------------------
        self._by_invoice = self.sales.groupby("invoice_no").indices
        self._by_stk_batch = self.sales.groupby(["stockist_code", "batch_no"]).indices
        self._claims_by_stk_batch = self.claims.groupby(["stockist_code", "batch_no"]).indices
        self._claims_by_no = self.claims.drop_duplicates("claim_no").set_index("claim_no", drop=False)
        for df in (self.sku, self.batch, self.stockist, self._claims_by_no):
            df.index.name = None            # index labels only: a name equal to a column makes pandas merges ambiguous
        self._aliases = _build_aliases(self.sku)

    # ---------------------------------------------------------------------------------------------
    # SKU / batch / stockist
    # ---------------------------------------------------------------------------------------------
    def sku_row(self, sku_code: str) -> Optional[pd.Series]:
        return self.sku.loc[sku_code] if sku_code in self.sku.index else None

    def batch_row(self, batch_no: str) -> Optional[pd.Series]:
        b = (batch_no or "").strip().upper()
        return self.batch.loc[b] if b in self.batch.index else None

    def pack_size(self, sku_code: str) -> Optional[int]:
        """Units in one box/strip from the SKU master pack text ('Strip of 10' -> 10). None if the pack has no number."""
        row = self.sku_row(sku_code)
        if row is None:
            return None
        m = re.search(r"(\d+)", str(row["pack"]))
        return int(m.group(1)) if m else None

    def stockist_cnf(self, stockist_code: str) -> Optional[str]:
        return str(self.stockist.loc[stockist_code, "cnf_code"]) if stockist_code in self.stockist.index else None

    def resolve_sku(self, text: str) -> Tuple[Optional[str], str]:
        """Turn a product name typed in an email ('Amox-Clav 625', 'Panto 40') into a SKU code.
        Returns (sku_code or None, how). It never guesses: if two SKUs fit, it returns None."""
        t = text.lower()
        m = re.search(r"\bPFL\d{4}\b", text.upper())
        if m and m.group(0) in self.sku.index:
            return m.group(0), "sku code quoted"
        for alias, sku in self._aliases["explicit"]:
            if alias in t:
                return sku, "alias '%s'" % alias
        words = re.findall(r"[a-z]{4,}", t)
        nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", t))
        cands: Dict[str, int] = {}
        for w in words:
            for sku, dwords in self._aliases["words"].items():
                if any(dw.startswith(w[:6]) or w.startswith(dw[:6]) for dw in dwords):
                    cands[sku] = cands.get(sku, 0) + 1
        if not cands:
            return None, "no product name found"
        if len(cands) > 1:  # use the strength number to separate e.g. Atorvastatin 10 mg vs 20 mg
            narrowed = [s for s in cands if any(n in self._aliases["nums"][s] for n in nums)]
            if len(narrowed) == 1:
                return narrowed[0], "name + strength"
            return None, "more than one SKU fits"
        return next(iter(cands)), "name"

    # ---------------------------------------------------------------------------------------------
    # primary sales (what was invoiced)
    # ---------------------------------------------------------------------------------------------
    def invoice_rows(self, invoice_no: str) -> pd.DataFrame:
        idx = self._by_invoice.get(invoice_no.strip().upper())
        return self.sales.iloc[idx] if idx is not None else self.sales.iloc[0:0]

    def supplied_to(self, stockist: str, batch_no: str) -> pd.DataFrame:
        idx = self._by_stk_batch.get((stockist, batch_no.strip().upper()))
        return self.sales.iloc[idx] if idx is not None else self.sales.iloc[0:0]

    def pts_on(self, sku_code: str, on: pd.Timestamp) -> Optional[Tuple[float, str]]:
        """PTS in force on a date = the PTS on the latest invoice line for that SKU dated on or before it (Doc 2 5.7)."""
        s = self.sales[(self.sales["sku_code"] == sku_code) & (self.sales["invoice_date"] <= on)]
        if s.empty:
            return None
        row = s.loc[s["invoice_date"].idxmax()]
        return float(row["pts_inr"]), "primary_sales.csv row %d" % int(row["source_row"])

    # ---------------------------------------------------------------------------------------------
    # claims register
    # ---------------------------------------------------------------------------------------------
    def claim_by_no(self, claim_no: str) -> Optional[pd.Series]:
        c = (claim_no or "").strip().upper()
        return self._claims_by_no.loc[c] if c in self._claims_by_no.index else None

    def claims_for(self, stockist: str, batch_no: str) -> pd.DataFrame:
        idx = self._claims_by_stk_batch.get((stockist, batch_no.strip().upper()))
        return self.claims.iloc[idx] if idx is not None else self.claims.iloc[0:0]

    def email_row(self, email_id: str) -> Optional[pd.Series]:
        r = self.emails[self.emails["email_id"].str.upper() == email_id.strip().upper()]
        return r.iloc[0] if len(r) else None


def _build_aliases(sku: pd.DataFrame) -> Dict[str, Any]:
    """Names stockists really type (Amox-Clav, Panto, Monte-LC, Iron folic) mapped to SKU codes.
    Explicit aliases cover the abbreviations that a first-word prefix cannot catch."""
    explicit = [
        ("amox-clav", "PFL1002"), ("amox clav", "PFL1002"), ("amoxclav", "PFL1002"),
        ("monte-lc", "PFL1301"), ("monte lc", "PFL1301"), ("montair", "PFL1301"),
        ("aceclo-pcm", "PFL1202"), ("aceclo pcm", "PFL1202"),
        ("iron folic", "PFL1104"), ("b-complex", "PFL1101"), ("b complex", "PFL1101"),
        ("multivit", "PFL1105"), ("diclo gel", "PFL1203"), ("cetirizine syp", "PFL1302"),
        ("ambroxol syp", "PFL1303"),
    ]
    explicit.sort(key=lambda x: -len(x[0]))
    words: Dict[str, List[str]] = {}
    nums: Dict[str, set] = {}
    for code, row in sku.iterrows():
        desc = str(row["product_description"]).lower()
        words[code] = [w for w in re.findall(r"[a-z]{5,}", desc.split("+")[0])][:1]
        nums[code] = set(re.findall(r"\b\d+(?:\.\d+)?\b", desc))
    return {"explicit": explicit, "words": words, "nums": nums}


@lru_cache(maxsize=1)
def get_data() -> Data:
    """The single shared Data object (loaded on first use, then reused)."""
    return Data()
