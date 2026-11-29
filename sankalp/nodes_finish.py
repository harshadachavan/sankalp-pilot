"""nodes_finish.py - the SHARED FINISH that every branch ends in (Final Agent Design, "Shared finish and accuracy").

Chain: draft_explanation (model) -> verify_numbers -> compose_output -> named owner decides.
It runs ONCE per request, after every claim line or stock row is saved.

  draft_explanation : one short reason per item, from check results only (the model never adds a fact).
  verify_numbers    : every fact in the text must match THAT item's own evidence, by type. Fails once: redraft. Fails again:
                      the fixed template, filled by code, is used for that item.
  compose_output    : decision first, then evidence rows (file+row or clause), the owner and the decision log.
A model reply can never change a decision: decisions are already set by code before the model is called.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from . import config as C
from . import llm
from .verify import fixed_template, violations
from .state import SankalpState


def jsonable(x: Any) -> Any:
    """Make any result JSON-safe: numpy numbers -> python, NaN/NaT -> None, Timestamps -> ISO text, DataFrames dropped."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items() if not isinstance(v, pd.DataFrame)}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if (isinstance(x, float) and math.isnan(x)) or (isinstance(x, np.floating) and np.isnan(x)) else float(x)
    if isinstance(x, (pd.Timestamp, np.datetime64)):
        return None if pd.isna(x) else str(pd.Timestamp(x))[:10]
    if x is pd.NaT:
        return None
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def pick_mixed(pairs: List[tuple], n: int, pinned: Sequence[Dict[str, Any]] = ()) -> List[Dict[str, Any]]:
    """Choose the stock / scheme items the finish explains. `pairs` are (value, item). `pinned` items come first, then up to
    n // 4 of each decision kind by value (so the screen is not ten items of one kind), then the rest by value, up to n in all."""
    ranked = [it for _, it in sorted(pairs, key=lambda p: -p[0])]
    shown, counts, per_kind = list(pinned), {}, max(1, n // 4)
    for it in ranked:
        if len(shown) < n and counts.get(it["decision"], 0) < per_kind:
            shown.append(it)
            counts[it["decision"]] = counts.get(it["decision"], 0) + 1
    for it in ranked:
        if len(shown) < n and all(it is not s for s in shown):
            shown.append(it)
    return shown


def _claim_items(line_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Turn each saved claim line into an item the finish can explain. Facts come from the claim itself and its evidence."""
    items = []
    for r in line_results:
        c = r.get("claim", {})
        facts = [str(x) for x in [
            "claim number %s" % c["claim_no"] if c.get("claim_no") else None, "stockist %s" % c["stockist_code"] if c.get("stockist_code") else None,
            "SKU %s" % c["sku_code"] if c.get("sku_code") else None, "batch %s" % c["batch_no"] if c.get("batch_no") else None,
            "claimed packs: %g" % c["qty"] if c.get("qty") else None, "claim date: %s" % c["claim_date"] if c.get("claim_date") else None,
            "batch expiry: %s" % c["expiry"] if c.get("expiry") else None, "invoice %s" % c["invoice_ref"] if c.get("invoice_ref") else None,
            "value INR: %g" % r["value_inr"] if r.get("value_inr") else None, "linked first claim %s" % r["linked_claim"] if r.get("linked_claim") else None,
        ] if x]
        extra = [{"fact": "rule %s" % rr["rule"], "value": rr["detail"], "source": "rule"} for rr in r.get("rule_results", [])]
        items.append({"id": "line-%s" % r["line_no"], "kind": "claim_line", "decision": r["decision"], "reason": r["reason"], "facts": facts,
                      "evidence": list(r.get("evidence", [])) + extra, "owner": r.get("owner"),
                      "template_only": bool(r.get("reasons")) and all(x in C.NO_MODEL_REASONS for x in r["reasons"])})
    return items


def draft_explanation(state: SankalpState) -> Dict[str, Any]:
    """The model writes one short reason per item (offline: the code template). On a redraft only the items that failed
    the fact check are asked again, with the problem facts listed."""
    items = state.get("items") or _claim_items(state.get("line_results", []))
    failed = state.get("failed_ids") or []
    target = [i for i in items if i["id"] in failed] if failed else items
    hints = {i["id"]: state.get("violations", {}).get(i["id"], []) for i in target} if failed else None
    # a result code alone settled (not a claim, not found) is not sent to the model: the template says it all, for free
    texts = llm.explain_items([i for i in target if not i.get("template_only")], state["usage"], hints)
    expl = dict(state.get("explanation") or {})
    src = dict(state.get("explain_source") or {})
    for i in target:
        template = fixed_template(i)
        expl[i["id"]] = texts.get(i["id"]) or template
        # label each text by what actually wrote it: the model can fail (or skip an item) after an earlier model call worked
        src[i["id"]] = "template" if expl[i["id"]] == template else "model"
    n_model = sum(src[i["id"]] == "model" for i in target)
    return {"items": items, "explanation": expl, "explain_source": src,
            "decision_log": ["draft_explanation: %d item(s) explained, %d by the model and %d by the code template%s" % (
                len(target), n_model, len(target) - n_model, " (redraft)" if failed else "")]}


def verify_numbers(state: SankalpState) -> Dict[str, Any]:
    """Every quantity, amount, date, batch, invoice, claim number, stockist, SKU and policy limit in each text must match that
    item's OWN evidence. First failure: redraft (MAX_EXPLANATION_RETRIES = 1). Second failure: the fixed template for that item."""
    items = {i["id"]: i for i in state["items"]}
    expl = dict(state["explanation"])
    src = dict(state.get("explain_source") or {})
    bad: Dict[str, List[str]] = {}
    for iid, text in expl.items():
        v = violations(text, items[iid]) if iid in items else []
        if v:
            bad[iid] = v
    retries = state.get("retries", 0)
    log = []
    if bad and retries >= C.MAX_EXPLANATION_RETRIES:      # second failure: fixed template, filled by code
        for iid in bad:
            expl[iid], src[iid] = fixed_template(items[iid]), "template (model text failed the fact check)"
        log.append("verify_numbers: %d item(s) failed twice -> fixed template used" % len(bad))
        bad = {}
    elif bad:
        retries += 1
        log.append("verify_numbers: %d item(s) mention facts not in their evidence -> redraft %d of %d" % (len(bad), retries, C.MAX_EXPLANATION_RETRIES))
    else:
        log.append("verify_numbers: every fact in %d text(s) matches its evidence" % len(expl))
    return {"explanation": expl, "explain_source": src, "failed_ids": list(bad), "violations": bad, "retries": retries, "decision_log": log}


def route_after_verify(state: SankalpState) -> str:
    """Pass -> compose_output. Fail the first time -> back to draft_explanation (redraft only the failed items)."""
    return "draft_explanation" if state.get("failed_ids") else "compose_output"


def _headline(results: List[Dict[str, Any]], task: str) -> str:
    if task == "claim":
        counts: Dict[str, int] = {}
        for r in results:
            counts[r["decision"]] = counts.get(r["decision"], 0) + 1
        return results[0]["decision"] if len(results) == 1 else ", ".join("%d %s" % (n, k.replace("_", " ")) for k, n in sorted(counts.items()))
    return "%d item(s) for a named owner to review" % len(results)


def compose_output(state: SankalpState) -> Dict[str, Any]:
    """Decision FIRST, then the evidence rows (file+row or clause), the owner and the decision log. The pilot writes nothing to SAP."""
    task = state.get("task")
    expl, src = state.get("explanation", {}), state.get("explain_source", {})
    results: List[Dict[str, Any]] = []
    if task == "claim":
        for it, r in zip(_claim_items(state.get("line_results", [])), state.get("line_results", [])):
            results.append({"line": r["line_no"], "decision": r["decision"], "reason": r["reason"], "explanation": expl.get(it["id"], ""),
                            "explanation_source": src.get(it["id"], ""), "owner": r.get("owner"), "flags": r.get("flags", []), "reasons": r.get("reasons", []), "linked_claim": r.get("linked_claim"),
                            "value_inr": r.get("value_inr"), "claim": r.get("claim", {}), "evidence": r.get("evidence", []), "rule_results": r.get("rule_results", []), "age": r.get("age")})
    else:
        for it in state.get("items", []):
            results.append({"id": it["id"], "kind": it["kind"], "decision": it["decision"], "reason": it["reason"], "explanation": expl.get(it["id"], ""),
                            "explanation_source": src.get(it["id"], ""), "owner": it.get("owner"), "facts": it.get("facts", []), "evidence": it.get("evidence", [])})
    usage = state["usage"].as_dict()
    out = {"task": task, "headline": _headline(results, task) if results else "nothing to show", "results": results, "summary": state.get("summary", {}),
           "tables": state.get("tables", {}), "owner": C.OWNERS.get(task), "input_type": state.get("input_type"), "input_meta": {k: v for k, v in (state.get("input_meta") or {}).items() if k != "row_json"},
           "decision_log": state.get("decision_log", []), "usage": usage, "as_of": C.AS_OF_DATE.isoformat(), "pilot_note": "Read only. The pilot recommends; a named person decides."}
    return {"output": jsonable(out)}


def error_end(state: SankalpState) -> Dict[str, Any]:
    """Unknown task or unusable input: return a plain error (never a guess)."""
    return {"output": jsonable({"task": state.get("task"), "error": state.get("error") or "Unknown task. Use claim, track, stock or scheme.", "results": [],
                                "decision_log": state.get("decision_log", []), "usage": state["usage"].as_dict()})}
