"""measure_cost.py - tokens and rupees per request (the panel wants MEASURED numbers, not estimates).

Two ways to run it (from the project root):
  python scripts/measure_cost.py            # LIVE: needs OPENROUTER_API_KEY. Calls the model for every claim email and reads the
                                            # token counts from the API responses. Set SANKALP_IN_PRICE, SANKALP_OUT_PRICE (USD per
                                            # million tokens, from your provider's price page) and SANKALP_USD_INR to also get rupees.
  python scripts/measure_cost.py --estimate # NO KEY: builds the exact prompts the pilot would send and counts characters / 4.
                                            # This is an ESTIMATE and is labelled as one. Use it only until you can run LIVE.
Options: --n 10   number of claim emails to use (default 10).
"""
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from sankalp import config as C  # noqa: E402
from sankalp import llm  # noqa: E402


def claim_email_ids(n: int):
    """The first n stored emails that are real claims (status questions and non-claims never reach the model)."""
    em = pd.read_csv(C.DATA_DIR / "claim_emails_clean.csv")
    ids = [r.email_id for r in em.itertuples() if llm.classify_email_intent(r.subject, r.body) == "claim"]
    return ids[:n]


def live(ids):
    from sankalp.graph import run
    rows = []
    for i in ids:
        u = run("claim", i)["usage"]
        rows.append(u)
        print("%-8s calls %d  in %5d  out %4d  INR %s" % (i, u["calls"], u["input_tokens"], u["output_tokens"], u["cost_inr"]))
    return rows


def estimate(ids):
    """chars/4 on the real prompts. The explanation payload mirrors llm.explain_items."""
    os.environ["SANKALP_LLM_MODE"] = "offline"
    from sankalp.graph import run
    from sankalp.nodes_finish import _claim_items
    em = pd.read_csv(C.DATA_DIR / "claim_emails_clean.csv").set_index("email_id")
    rows = []
    for i in ids:
        out = run("claim", i)
        e_in = len(llm._EXTRACT_SYSTEM) + len("<email>\nSubject: %s\n\n%s\n</email>" % (em.loc[i, "subject"], em.loc[i, "body"]))
        e_out = 160 * len(out["results"])
        lr = [{"line_no": r["line"], "decision": r["decision"], "reason": r["reason"], "claim": r["claim"], "evidence": r["evidence"], "rule_results": r["rule_results"],
               "owner": r["owner"], "value_inr": r["value_inr"], "linked_claim": r["linked_claim"]} for r in out["results"]]
        payload = [{"id": it["id"], "recommendation": it["decision"], "reasons": it["reason"], "facts": it["facts"][:12], "fix": []} for it in _claim_items(lr)]
        x_in = len(llm._EXPLAIN_SYSTEM) + len(json.dumps(payload, ensure_ascii=False))
        x_out = 240 * len(payload)
        rows.append({"calls": 2, "input_tokens": (e_in + x_in) // 4, "output_tokens": (e_out + x_out) // 4, "cost_inr": None})
        print("%-8s ~in %5d  ~out %4d  (estimate)" % (i, rows[-1]["input_tokens"], rows[-1]["output_tokens"]))
    return rows


if __name__ == "__main__":
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 10
    ids = claim_email_ids(n)
    if "--estimate" in sys.argv:
        rows, label = estimate(ids), "ESTIMATE (characters / 4, not measured)"
    elif llm.model_available():
        rows, label = live(ids), "MEASURED from API usage"
    else:
        sys.exit("No OPENROUTER_API_KEY set. Set it for a LIVE measurement, or add --estimate for a labelled estimate.")
    tin, tout = statistics.mean(r["input_tokens"] for r in rows), statistics.mean(r["output_tokens"] for r in rows)
    print("\n%s over %d claim emails: average %.0f input + %.0f output tokens per request, %.1f model calls" % (label, len(rows), tin, tout, statistics.mean(r["calls"] for r in rows)))
    costs = [r["cost_inr"] for r in rows if r["cost_inr"] is not None]
    if costs:
        print("average INR per request: %.4f   (x 1,000 requests a month = INR %.0f)" % (statistics.mean(costs), statistics.mean(costs) * 1000))
    else:
        print("INR per request: not shown. Set SANKALP_IN_PRICE, SANKALP_OUT_PRICE and SANKALP_USD_INR to your provider's current prices.")
