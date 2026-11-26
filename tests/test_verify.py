"""test_verify.py - the accuracy guardrail: a model text may only mention facts that are in the item's OWN evidence."""
from sankalp.verify import fixed_template, violations

ITEM = {"id": "line-1", "decision": "approve", "reason": "Every check passed (C1.5 to C5.2).",
        "facts": ["claim number CLM-2607-02627", "batch K2440124", "claimed packs: 689", "claim date: 2026-07-29"],
        "evidence": [{"fact": "claim value", "value": 68004.3, "source": "computed in code"},
                     {"fact": "invoice row", "value": "INV/S02/2503/033678", "source": "primary_sales.csv row 36314"}]}


def test_text_with_only_known_facts_passes():
    assert violations("Claim CLM-2607-02627 for batch K2440124 covers 689 packs worth 68,004.30 on invoice INV/S02/2503/033678.", ITEM) == []


def test_an_invented_quantity_is_caught():
    assert "number:700.0" in violations("The claim covers 700 packs.", ITEM)


def test_an_invented_batch_date_or_invoice_is_caught():
    assert any(v.startswith("batch:") for v in violations("Batch K2440999 is fine.", ITEM))
    assert any(v.startswith("date:") for v in violations("Dated 2026-08-01.", ITEM))
    assert any(v.startswith("invoice:") for v in violations("See INV/S02/2503/099999.", ITEM))
    assert any(v.startswith("stockist:") for v in violations("Stockist STK0999 asked.", ITEM))


def test_the_fixed_template_always_passes_the_check():
    assert violations(fixed_template(ITEM), ITEM) == []


REJECTED = {"id": "line-2", "decision": "reject", "reason": "Stopped at C3.1: OUTSIDE_WINDOW: not within 90 days before expiry",
            "facts": ["batch K2440124"], "evidence": []}
NEEDS_PERSON = {"id": "line-3", "decision": "needs_person", "reason": "NO_INVOICE_NOT_APPROVED: a written Area Manager approval is missing.",
                "facts": [], "evidence": []}


def test_a_text_that_contradicts_the_decision_is_caught():
    assert "verdict:approve" in violations("Recommend approve: batch K2440124 is fine.", REJECTED)
    assert "verdict:reject" in violations("This claim should be rejected.", NEEDS_PERSON)
    assert "verdict:approve" in violations("It can be approved.", NEEDS_PERSON)


def test_a_text_that_agrees_with_the_decision_passes():
    assert violations("Recommend reject: batch K2440124 is outside the 90 day window.", REJECTED) == []
    assert violations("Claim CLM-2607-02627 can be approved.", ITEM) == []
    assert violations("A written approval from the Area Manager is missing, so a person decides.", NEEDS_PERSON) == []


def test_templates_never_fail_the_verdict_check():
    for it in (ITEM, REJECTED, NEEDS_PERSON):
        assert violations(fixed_template(it), it) == []
