"""run_checks.py - runs the pilot on every record in checks/check_set.csv and compares with the hand-written expected answer.

How to run (from the project root):    python checks/run_checks.py
Add --verbose to see the reason for every case.   Exit code 0 = every case right, 1 = at least one wrong.

Why this file exists: the panel asks for a check set (Brief p.5). Each row names its source file and row, the expected
decision, and a short text that must appear in the pilot's reason/flags. The run is OFFLINE (no model, no cost) so
the result is repeatable; the model only reads emails and explains, it never decides.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("SANKALP_LLM_MODE", "offline")           # decisions never depend on the model
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sankalp.graph import run  # noqa: E402


def load_cases(path: Path = ROOT / "checks" / "check_set.csv"):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def check_case(case: dict) -> dict:
    """Run one case and return {pass, got, why}. Claims are compared per line; stock/scheme/track by 'any result has the decision'."""
    params = json.loads(case["params"]) if case["params"] else {}
    out = run(case["task"], case["input"], params)
    want, text = case["expected_decision"], case["expected_text"]
    if out.get("error"):
        return {"pass": False, "got": "error: " + out["error"], "why": ""}
    if case["task"] == "claim":
        line = int(case["line"] or 1)
        res = [r for r in out["results"] if r["line"] == line]
        if not res:
            return {"pass": False, "got": "no line %d (got %d lines)" % (line, len(out["results"])), "why": ""}
        r = res[0]
        blob = " ".join([r["reason"]] + list(r.get("flags", [])) + list(r.get("reasons", [])))
        ok = r["decision"] == want and (not text or text.lower() in blob.lower())
        return {"pass": ok, "got": r["decision"], "why": r["reason"][:140]}
    if case["task"] == "track":
        pairs = dict(p.split("=") for p in text.split(";")) if text else {}
        ok = any(r["decision"] == want for r in out["results"]) and all(abs(float(out["summary"].get(k, -1)) - float(v)) < 0.01 for k, v in pairs.items())
        return {"pass": ok, "got": json.dumps({k: out["summary"].get(k) for k in pairs}), "why": ""}
    decisions = [r["decision"] for r in out["results"]]
    blob = " ".join(r["reason"] + " ".join(r.get("facts", [])) for r in out["results"])
    ok = want in decisions and (not text or text.lower() in blob.lower())
    return {"pass": ok, "got": ", ".join(sorted(set(decisions))), "why": out["results"][0]["reason"][:140] if out["results"] else ""}


def main() -> int:
    cases = load_cases()
    verbose = "--verbose" in sys.argv
    wrong, rows = 0, []
    for c in cases:
        r = check_case(c)
        rows.append({**c, **{"got": r["got"], "pass": r["pass"]}})
        wrong += 0 if r["pass"] else 1
        print("%-5s %-6s expected %-24s got %-28s %s" % ("PASS" if r["pass"] else "FAIL", c["case_id"], c["expected_decision"], r["got"][:28], ("| " + r["why"]) if (verbose or not r["pass"]) else ""))
    print("\n%d / %d check-set records right" % (len(cases) - wrong, len(cases)))
    with open(ROOT / "checks" / "last_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
