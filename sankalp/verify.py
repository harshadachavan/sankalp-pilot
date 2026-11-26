"""verify.py - the accuracy guardrail (G5, G6, Change 13).

The model writes ONE short reason per item. This file then checks that every fact in that text exists in that
item's OWN evidence, by type (quantity/amount, date, batch, invoice, claim number, stockist, SKU, C&F, limit).
The text may also not state a verdict (approve/accept/eligible for credit, or reject/decline/deny/refuse) other than the
item's DECISION. Words quoted from the item's own code-written reason or facts are not counted.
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
# Verdict words, by the verdict they state. "approval", "APPROVAL_..." and "NO_INVOICE_NOT_APPROVED" are NOT verdicts (\b and the
# word endings below exclude them). "not eligible ..." is a reject, so the approve pattern skips "eligible" right after "not ".
_VERDICT_WORDS = {
    "approve": re.compile(r"\b(?:approv(?:e|es|ed|ing)|accept(?:s|ed|ing)?|(?<!not )eligible for (?:a )?credit)\b", re.I),
    "reject": re.compile(r"\b(?:reject(?:s|ed|ing)?|declin(?:e|es|ed|ing)|den(?:y|ies|ied|ying)|refus(?:e|es|ed|ing)|not eligible)\b", re.I),
}
# the only verdict a text may state comes from the DECISION alone (never from the reason: a needs-a-person reason can say
# "cannot be checked or rejected", and that must not let the model write "reject")
_ALLOWED_VERDICT = {"approve": {"approve"}, "reject": {"reject"}}


def _verdicts(text: str) -> Set[str]:
    """The verdicts a text states: a subset of {'approve', 'reject'}."""
    return {v for v, p in _VERDICT_WORDS.items() if p.search(text or "")}


def _without_code_text(text: str, item: Dict[str, Any]) -> str:
    """The text with the item's own code-written reason and facts blanked out: quoting what code wrote (as the fixed template
    does) is always allowed, so only the words the MODEL added are scanned for a verdict."""
    out = text or ""
    for quoted in sorted([str(item.get("reason") or "")] + [str(f) for f in item.get("facts", [])], key=len, reverse=True):
        if quoted:
            out = out.replace(quoted, " ")
    return out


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
    allowed["verdict"] = _ALLOWED_VERDICT.get(str(item.get("decision", "")), set())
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
    for v in sorted(_verdicts(_without_code_text(text, item)) - allowed["verdict"]):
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
