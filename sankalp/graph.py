"""graph.py - wires every node into ONE LangGraph workflow and exposes run().

One graph, four branches (claim, track, stock, scheme). route_task picks the branch from the screen button; every branch
ends in the same shared finish (draft_explanation -> verify_numbers -> compose_output) and a named person decides.

Nodes are plain functions (nodes_*.py). Edges that always go to the same next step are add_edge. Routing decisions are
conditional edges (add_conditional_edges): route_task, route_input, route_after_eligibility, route_after_proof,
more_lines, route_after_verify. The claim loop (select_line ... finish_line -> more_lines) runs one claim line at a time.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, Optional

from langgraph.graph import END, START, StateGraph

from . import config as C
from . import nodes_claims as N
from . import nodes_finish as F
from . import nodes_scheme as S
from . import nodes_stock as K
from . import nodes_tracking as T
from .llm import Usage
from .state import SankalpState


def route_task(state: SankalpState) -> str:
    """The screen button sets the task: /claims -> claim, track; /stock -> stock, scheme. An unknown task is an error (Change 17)."""
    return {"claim": "intake", "track": "load_register", "stock": "prepare_data", "scheme": "load_scheme_lines"}.get(state.get("task", ""), "error_end")


def after_intake(state: SankalpState) -> str:
    """After intake: an unusable input ends in a plain error, otherwise route_input chooses the claim path."""
    return "error_end" if state.get("error") else N.route_input(state)


def after_clean(state: SankalpState) -> str:
    """If cleaning already produced a final result (claim not in the register), go straight to the shared finish."""
    return "select_line" if state.get("lines") else "draft_explanation"


@lru_cache(maxsize=1)
def build_graph():
    """Build and compile the workflow once."""
    g = StateGraph(SankalpState)
    # ---- claims branch ------------------------------------------------------------------------------
    for name, fn in (("intake", N.intake), ("extract_fields", N.extract_fields), ("clean_and_lookup", N.clean_and_lookup), ("status_lookup", N.status_lookup),
                     ("not_a_claim", N.not_a_claim), ("select_line", N.select_line), ("eligibility_checks", N.eligibility_checks), ("proof_checks", N.proof_checks),
                     ("value_claim", N.value_claim), ("attach_supply", N.attach_supply), ("finish_line", N.finish_line)):
        g.add_node(name, fn)
    # ---- tracking, stock, scheme branches -----------------------------------------------------------
    for name, fn in (("load_register", T.load_register), ("age_days", T.age_days), ("verification_age", T.verification_age),
                     ("prepare_data", K.prepare_data), ("stock_position", K.stock_position), ("allocation_review", K.allocation_review), ("expiry_checks", K.expiry_checks),
                     ("dispatch_checks", K.dispatch_checks), ("save_stock_results", K.save_stock_results),
                     ("load_scheme_lines", S.load_scheme_lines), ("minimum_order", S.minimum_order), ("scheme_checks", S.scheme_checks)):
        g.add_node(name, fn)
    # ---- shared finish ------------------------------------------------------------------------------
    for name, fn in (("draft_explanation", F.draft_explanation), ("verify_numbers", F.verify_numbers), ("compose_output", F.compose_output), ("error_end", F.error_end)):
        g.add_node(name, fn)

    # route_task: the first decision of the graph
    g.add_conditional_edges(START, route_task, {"intake": "intake", "load_register": "load_register", "prepare_data": "prepare_data",
                                                "load_scheme_lines": "load_scheme_lines", "error_end": "error_end"})
    # claims
    g.add_conditional_edges("intake", after_intake, {"extract_fields": "extract_fields", "clean_and_lookup": "clean_and_lookup", "status_lookup": "status_lookup",
                                                    "not_a_claim": "not_a_claim", "error_end": "error_end"})
    g.add_edge("extract_fields", "clean_and_lookup")
    g.add_conditional_edges("clean_and_lookup", after_clean, {"select_line": "select_line", "draft_explanation": "draft_explanation"})
    g.add_edge("status_lookup", "draft_explanation")
    g.add_edge("not_a_claim", "draft_explanation")
    g.add_edge("select_line", "eligibility_checks")
    g.add_conditional_edges("eligibility_checks", N.route_after_eligibility, {"proof_checks": "proof_checks", "finish_line": "finish_line"})
    g.add_conditional_edges("proof_checks", N.route_after_proof, {"value_claim": "value_claim", "finish_line": "finish_line"})
    g.add_edge("value_claim", "attach_supply")
    g.add_edge("attach_supply", "finish_line")
    g.add_conditional_edges("finish_line", N.more_lines, {"select_line": "select_line", "draft_explanation": "draft_explanation"})
    # tracking
    g.add_edge("load_register", "age_days")
    g.add_edge("age_days", "verification_age")
    g.add_edge("verification_age", "draft_explanation")
    # stock (one straight chain over whole tables)
    for a, b in (("prepare_data", "stock_position"), ("stock_position", "allocation_review"), ("allocation_review", "expiry_checks"),
                 ("expiry_checks", "dispatch_checks"), ("dispatch_checks", "save_stock_results"), ("save_stock_results", "draft_explanation")):
        g.add_edge(a, b)
    # scheme
    g.add_edge("load_scheme_lines", "minimum_order")
    g.add_edge("minimum_order", "scheme_checks")
    g.add_edge("scheme_checks", "draft_explanation")
    # shared finish
    g.add_edge("draft_explanation", "verify_numbers")
    g.add_conditional_edges("verify_numbers", F.route_after_verify, {"draft_explanation": "draft_explanation", "compose_output": "compose_output"})
    g.add_edge("compose_output", END)
    g.add_edge("error_end", END)
    return g.compile()


def run(task: str, raw_input: str = "", params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run one request through the graph and return the final output dict (decision first, evidence, owner, log, token usage)."""
    state: Dict[str, Any] = {"task": task, "raw_input": raw_input or "", "params": params or {}, "usage": Usage(), "decision_log": ["route_task: task = %s" % task],
                             "line_results": [], "explanation": {}, "items": [], "retries": 0}
    final = build_graph().invoke(state, config={"recursion_limit": C.RECURSION_LIMIT})
    return final["output"]


def mermaid() -> str:
    """The compiled graph as a Mermaid diagram (used by scripts/export_graph.py and the README)."""
    return build_graph().get_graph().draw_mermaid()
