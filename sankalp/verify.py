"""verify.py - the accuracy guardrail (G5, G6, Change 13).

The model writes ONE short reason per item. This file then checks that every fact in that text exists in that
item's OWN evidence, by type (quantity/amount, date, batch, invoice, claim number, stockist, SKU, C&F, limit).
The text may also not state a verdict (approve / reject) that differs from the item's decision.
If a fact is missing from the evidence the text is rejected: redraft once, then use the fixed template that
code fills from the evidence itself (a template cannot fail this check by construction).

A model reply can never change a decision: decisions are set by rules.py/nodes before the model is called.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Set

# patterns for each fact TYPE we police
_PATTERNS = {
    "date": r"\b\d{4}-\d{2}-\d{2}\b",
    "batch": r"\b[A-Z]\d{7}\b",
    "invoice": r"\bINV[/-][A-Z0-9]{3}[/-]\d{4}[/-]\d{4,6}\b",
    "claim_no": r"\bCLM-\d{4}-\d{5}\b",
    "stockist": r"\bSTK\d{4}\b",
    "sku": r"\bPFL\d{4}\b",
    "cnf": r"\bCF-[A-Z]\d{2}\b",
}
_NUMBER = re.compile(r"(?<![A-Za-z0-9/-])\d[\d,]*(?:\.\d+)?")
# a verdict word: approve/approved/approving, reject/rejected/rejecting (NOT "approval" or "NO_INVOICE_NOT_APPROVED")
_VERDICT = re.compile(r"\b(approv(?:e|ed|ing)|reject(?:ed|ing)?)\b", re.I)


def _verdicts(text: str) -> Set[str]:
    """The verdicts a text states, as 'approve' / 'reject'."""
    return {"approve" if w.lower().startswith("approv") else "reject" for w in _VERDICT.findall(text or "")}


def _numbers(text: str) -> Set[float]:
    """All numbers in a text as floats (commas stripped)."""
    out: Set[float] = set()
    for m in _NUMBER.findall(text or ""):
        try:
            out.add(round(float(m.replace(",", "")), 4))
        except ValueError:
            pass
    return out


def allowed_facts(item: Dict[str, Any]) -> Dict[str, Set[Any]]:
    """Everything the text may mention, built ONLY from this item's own evidence, facts and decision reasons."""
    blob = " ".join(
        [str(item.get("decision", "")), str(item.get("reason", ""))]
        + [str(f) for f in item.get("facts", [])]
        + ["%s %s %s" % (e.get("fact"), e.get("value"), e.get("source")) for e in item.get("evidence", [])]
    )
    allowed: Dict[str, Set[Any]] = {t: set(re.findall(p, blob)) for t, p in _PATTERNS.items()}
    # dates inside the text are compared in ISO form; evidence already uses ISO form
    nums = _numbers(blob)
    # pieces of ids/dates are numbers too (e.g. the 2025 in 2025-04-01 or the row number in 'row 4060')
    for t in ("date", "batch", "invoice", "claim_no", "stockist", "sku", "cnf"):
        for token in allowed[t]:
            nums |= _numbers(str(token).replace("-", " ").replace("/", " "))
    allowed["number"] = nums
    # a text may only state a verdict that the item's own decision, reason or facts state (so it can never contradict the decision)
    allowed["verdict"] = _verdicts(" ".join([str(item.get("decision", "")), str(item.get("reason", ""))] + [str(f) for f in item.get("facts", [])]))
    return allowed


def violations(text: str, item: Dict[str, Any]) -> List[str]:
    """Return the facts in `text` that are NOT backed by the item's evidence (empty list = the text is safe)."""
    allowed = allowed_facts(item)
    bad: List[str] = []
    for t, p in _PATTERNS.items():
        for tok in re.findall(p, text or ""):
            if tok not in allowed[t]:
                bad.append("%s:%s" % (t, tok))
    # numbers: strip the typed tokens first so ids/dates are not double counted as plain numbers
    stripped = text or ""
    for p in _PATTERNS.values():
        stripped = re.sub(p, " ", stripped)
    for n in _numbers(stripped):
        if n not in allowed["number"]:
            bad.append("number:%s" % n)
    for v in sorted(_verdicts(text) - allowed["verdict"]):
        bad.append("verdict:%s" % v)
    return bad


def fixed_template(item: Dict[str, Any]) -> str:
    """The plain sentence code writes when the model text fails the check. Built from the item's own facts only."""
    parts = ["Recommendation: %s." % str(item.get("decision", "needs_person")).replace("_", " ")]
    if item.get("reason"):
        parts.append(str(item["reason"]))
    facts = item.get("facts", [])
    if facts:
        parts.append("Key facts: " + "; ".join(str(f) for f in facts[:5]) + ".")
    if not any("named person decides" in x for x in parts):
        parts.append("A named person decides.")
    return " ".join(parts)
