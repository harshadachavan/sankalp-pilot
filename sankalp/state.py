"""state.py - the ONE shared state record that flows through the LangGraph (Final Agent Design, "Shared state").

Rules from the design:
  * Per-line fields (claim, evidence, flags ...) are cleared after each claim line is saved.
  * Lists that must survive (line_results, decision_log) use a reducer so they are appended, never overwritten.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Optional
from typing_extensions import TypedDict


class SankalpState(TypedDict, total=False):
    # ---- kept across all lines / branches -------------------------------------------------------
    task: str                  # claim | track | stock | scheme (set by the screen button)
    raw_input: str             # the pasted email / register row / query text (always treated as DATA)
    input_type: str            # email | register_row | status_query | none
    params: Dict[str, Any]     # optional filters from the screen (e.g. cnf_code, stockist_code, quarter)
    input_meta: Dict[str, Any] # e.g. received date, mailbox stockist code, injection warning
    lines: List[Dict[str, Any]]            # every extracted claim line
    line_index: int                        # which line is being checked now
    line_results: Annotated[List[Dict[str, Any]], operator.add]  # saved result per line (never overwritten)
    explanation: Dict[str, str]            # item id -> short reason written for the owner
    explain_source: Dict[str, str]         # item id -> model | template | template (failed the fact check)
    failed_ids: List[str]                  # items whose text failed verify_numbers (redraft only these)
    violations: Dict[str, List[str]]       # item id -> the facts that were not in its evidence
    retries: int                           # number of redrafts used (at most MAX_EXPLANATION_RETRIES)
    decision_log: Annotated[List[str], operator.add]  # audit log, one line per step
    items: List[Dict[str, Any]]            # what the shared finish explains (claims lines or flagged stock/scheme items)
    summary: Dict[str, Any]                # headline numbers for the branch (counts, rupees)
    tables: Dict[str, Any]                 # evidence tables shown on screen (each row names its source)
    usage: Dict[str, Any]                  # model tokens used by this request
    output: Dict[str, Any]                 # the final result handed to the named owner
    error: Optional[str]                   # set when the request cannot run (unknown task, bad input)

    # ---- per claim line (cleared after finish_line saves the line) --------------------------------
    claim: Dict[str, Any]                  # the current line's fields
    missing_fields: List[str]              # fields that were not found
    evidence: List[Dict[str, Any]]         # each fact with its file and row, or policy clause
    rule_results: List[Dict[str, Any]]     # one entry per rule: id, passed, detail
    flags: List[str]                       # problems that let the checks continue
    fails: List[str]                       # kept for readability: problems recorded as fails
    stop: Optional[Dict[str, Any]]         # a problem that stops this line: {"outcome","reason","rule"}
    linked_claim: Optional[str]            # the first claim, when this line repeats it
    value_inr: Optional[float]             # claim value at PTS
    decision: Optional[str]                # approve | reject | needs_person | separate_route | not_found
    owner: Optional[str]                   # who acts

    # ---- stock branch only ------------------------------------------------------------------------
    stock_df: Any                          # pandas table built once
    batch_flags: List[Dict[str, Any]]      # per-batch expiry flags
    dispatch_flags: List[Dict[str, Any]]   # per-invoice-line dispatch flags
    allocation_draft: List[Dict[str, Any]] # allocation changes for Vaishali (one row per C&F and SKU)
    return_requests: List[Dict[str, Any]]  # CDC return requests, one row per C&F and batch

    # ---- tracking branch only ---------------------------------------------------------------------
    tracking_rows: List[Dict[str, Any]]

    # ---- scheme branch only -----------------------------------------------------------------------
    scheme_lines: List[Dict[str, Any]]
    scheme_flags: List[Dict[str, Any]]


# The keys that are wiped after a claim line is saved (so one line can never leak into the next).
PER_LINE_KEYS = (
    "claim", "missing_fields", "evidence", "rule_results", "flags", "fails",
    "stop", "linked_claim", "value_inr", "decision", "owner",
)


def clear_line_fields() -> Dict[str, Any]:
    """Return the update that resets every per-line field (used by finish_line)."""
    return {
        "claim": {}, "missing_fields": [], "evidence": [], "rule_results": [], "flags": [],
        "fails": [], "stop": None, "linked_claim": None, "value_inr": None, "decision": None, "owner": None,
    }
