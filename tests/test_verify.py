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


REASON_SAYS_APPROVED = {"id": "line-4", "decision": "needs_person", "reason": "The quantity is not approved by the Area Manager.",
                        "facts": [], "evidence": []}
REASON_SAYS_REJECTED = {"id": "line-5", "decision": "needs_person",       # the real C09 wording (batch predates the data)
                        "reason": "BATCH_PREDATES_THE_DATA: batch L2200185 is not in batch_master, so it cannot be checked or rejected",
                        "facts": ["batch L2200185"], "evidence": []}


def test_a_text_that_contradicts_the_decision_is_caught():
    assert "verdict:approve" in violations("Recommend approve: batch K2440124 is fine.", REJECTED)
    assert "verdict:reject" in violations("This claim should be rejected.", NEEDS_PERSON)
    assert "verdict:approve" in violations("It can be approved.", NEEDS_PERSON)


def test_a_verdict_word_in_the_reason_does_not_unlock_that_verdict():
    """Only the DECISION sets the allowed verdict: a reason saying 'approved' or 'rejected' must not let the model say it."""
    assert "verdict:approve" in violations("Recommend approve.", REASON_SAYS_APPROVED)
    assert "verdict:reject" in violations("Batch L2200185 should be rejected.", REASON_SAYS_REJECTED)


def test_other_verdict_words_are_caught():
    assert "verdict:approve" in violations("We accept this claim.", REJECTED)
    assert "verdict:approve" in violations("The stockist is eligible for credit.", NEEDS_PERSON)
    for text in ("Decline the claim.", "The credit is denied.", "Refuse it.", "It is not eligible for credit."):
        assert "verdict:reject" in violations(text, ITEM), text
        assert "verdict:approve" not in violations(text, ITEM), text      # "not eligible for credit" is not an approve


def test_a_text_that_agrees_with_the_decision_passes():
    assert violations("Recommend reject: batch K2440124 is outside the 90 day window.", REJECTED) == []
    assert violations("Declined: batch K2440124 is outside its window.", REJECTED) == []
    assert violations("Claim CLM-2607-02627 can be approved.", ITEM) == []
    assert violations("A written approval from the Area Manager is missing, so a person decides.", NEEDS_PERSON) == []


def test_quoting_the_code_written_reason_is_allowed():
    """The fixed template quotes the reason word for word; that must pass even when the reason says 'rejected'."""
    assert violations("A person decides. " + REASON_SAYS_REJECTED["reason"], REASON_SAYS_REJECTED) == []


def test_templates_never_fail_the_verdict_check():
    for it in (ITEM, REJECTED, NEEDS_PERSON, REASON_SAYS_APPROVED, REASON_SAYS_REJECTED):
        assert violations(fixed_template(it), it) == [], it["id"]
