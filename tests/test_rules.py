"""test_rules.py - one test per rule in sankalp/rules.py (plain inputs, plain answers). Each test names the rule it proves."""
from datetime import date

from sankalp import config as C
from sankalp import rules as R


def test_r20_claim_number_format():
    assert R.validate_claim_number_format("CLM-2607-02627")["valid"]
    assert not R.validate_claim_number_format("CLM-2613-00001")["valid"]       # month 13
    assert not R.validate_claim_number_format("CLM-26-1")["valid"]              # wrong shape
    assert R.validate_claim_number_format("")["valid"] and R.validate_claim_number_format(None)["valid"]   # blank is fine


def test_c13_invoice_standardised():
    assert R.normalise_invoice_no("INV-S02-2510-053444") == "INV/S02/2510/053444"
    assert R.normalise_invoice_no("inv/s02/2510/053444 ") == "INV/S02/2510/053444"
    assert R.normalise_invoice_no(None) == ""


def test_c13_boxes_need_a_pack_size():
    assert R.boxes_to_packs(43, 10) == 430
    assert R.boxes_to_packs(5, None) is None                                     # unclear: a person decides


def test_c21a_three_way_invoice_route():
    assert R.route_invoice_c21a("", False) == "BLANK_SKIP_C22_C23_TO_C30"
    assert R.route_invoice_c21a("INV/1", True) == "FOUND_TO_C22"
    assert R.route_invoice_c21a("INV/1", False) == "QUOTED_NOT_FOUND_LOOKUP_PRIOR_CLAIMS_NEEDS_PERSON"


def test_c21_claim_labels():
    assert R.classify_label("Near expiry") == R.NE and R.classify_label("Expired.") == R.EXPIRED
    assert R.classify_label("Breakage in transit") == R.BED and R.classify_label("Short supply") == R.SHORT
    assert R.classify_label("saleable return") == R.SALEABLE and R.classify_label("price drop claim") == R.PRICE_DROP
    assert R.classify_label("expiry claim") is None                              # generic: the dates decide


def test_r4_r5_r6_windows():
    exp = date(2026, 6, 30)
    assert R.window_check(R.NE, date(2026, 4, 1), exp, None)["outcome"] == "pass"            # 90 days before
    assert R.window_check(R.NE, date(2026, 3, 31), exp, None)["outcome"] == "reject"         # 91 days before
    assert R.window_check(R.EXPIRED, date(2026, 9, 28), exp, None)["outcome"] == "pass"      # 90 days after
    assert R.window_check(R.EXPIRED, date(2026, 9, 29), exp, None)["outcome"] == "reject"
    assert R.expired_limit_days("2024-03-15") == 180 and R.expired_limit_days("2024-04-01") == 90   # R6 cut-over


def test_q7_expiry_day_fits_both_windows():
    exp = date(2026, 6, 30)
    assert R.in_ne_window(exp, exp) and R.in_expired_window(exp, exp)
    assert R.window_check(R.NE, exp, exp, None)["outcome"] == "pass"
    assert R.window_check(R.EXPIRED, exp, exp, None)["outcome"] == "pass"            # not a type mismatch


def test_change8_type_mismatch_goes_to_a_person():
    exp = date(2026, 6, 30)
    r = R.window_check(R.NE, date(2026, 8, 1), exp, None)                            # labelled NE, dates fit Expired
    assert r["outcome"] == "needs_person" and "TYPE_MISMATCH" in r["reason"]
    assert R.window_check(R.EXPIRED, date(2026, 5, 1), exp, None)["outcome"] == "needs_person"


def test_r7_r8_transit_window_is_7_days_from_invoice():
    inv = date(2026, 5, 1)
    assert R.window_check(R.SHORT, date(2026, 5, 8), date(2027, 1, 1), inv)["outcome"] == "pass"
    assert R.window_check(R.SHORT, date(2026, 5, 9), date(2027, 1, 1), inv)["outcome"] == "reject"
    assert R.window_check(R.BED, date(2026, 5, 2), date(2027, 1, 1), None)["outcome"] == "needs_person"   # no invoice date


def test_c43_no_invoice_needs_all_four_conditions():
    base = dict(claim_date_iso="2025-05-01", approval_text="Approved for CLM-2505-00123 after checking", claim_no="CLM-2505-00123")
    assert R.check_c43_no_invoice_approval(True, True, **base)["passed"]
    assert not R.check_c43_no_invoice_approval(False, True, **base)["passed"]       # no supply match
    assert not R.check_c43_no_invoice_approval(True, False, **base)["passed"]       # quantity above supply
    assert not R.check_c43_no_invoice_approval(True, True, **{**base, "claim_date_iso": "2025-03-31"})["passed"]   # before 1 Apr 2025
    assert not R.check_c43_no_invoice_approval(True, True, **{**base, "approval_text": "Approved."})["passed"]      # bare 'Approved.'
    assert R.check_c43_no_invoice_approval(True, True, "2025-05-01", "AM ok: STK0001 B01 qty 10", stockist_code="STK0001", batch_no="B01", qty_claimed=10)["passed"]


def test_c45_never_matches_itself_and_links_the_first_claim():
    recs = [{"claim_no": "A", "stockist_code": "S", "batch_no": "B", "claim_date": "2025-01-10", "status": "Credited"},
            {"claim_no": "B", "stockist_code": "S", "batch_no": "B", "claim_date": "2025-02-10", "status": "Pending"}]
    assert not R.check_c45_prior_claim(recs, "A", "S", "B", "2025-01-10")["has_prior"]
    r = R.check_c45_prior_claim(recs, "B", "S", "B", "2025-02-10")
    assert r["has_prior"] and r["linked_claim"] == "A" and r["already_credited"]    # double credit flagged for reversal


def test_c51_claim_value():
    assert R.claim_value(689, 98.7) == 68004.3


def test_r16_credit_note_age_is_shown_not_a_flag():
    a = R.credit_note_age_days("2026-07-29", None, date(2026, 9, 30))
    assert a["days"] == 63 and a["late"] and a["pending"]
    assert not R.credit_note_age_days("2026-07-01", "2026-07-20", date(2026, 9, 30))["late"]


def test_d4_batch_status_thresholds():
    assert R.batch_status(59, 0.9) == "blocked"                                   # under 60 days
    assert R.batch_status(200, 0.59) == "at_risk"                                 # under 60% RSL
    assert R.batch_status(200, 0.65) == "early_warning"                           # 60% to 70%
    assert R.batch_status(200, 0.70) == "ok"
    assert abs(R.rsl_fraction("2027-03-31", "2025-04-11", "2026-09-30") - 0.2497) < 0.01


def test_cdc_return_needs_all_three_conditions():
    assert R.evaluate_cdc_return_eligibility(2.5, 65, 550_000)["eligible_for_cdc_return"]
    assert not R.evaluate_cdc_return_eligibility(2.5, 55, 550_000)["eligible_for_cdc_return"]    # RSL after transit
    assert not R.evaluate_cdc_return_eligibility(2.5, 65, 450_000)["eligible_for_cdc_return"]    # under INR 5 lakh
    assert not R.evaluate_cdc_return_eligibility(1.9, 65, 550_000)["eligible_for_cdc_return"]    # not in excess


def test_k3_minimum_order_paid_packs_only():
    assert R.scheme_minimum_check(1000, 1000, 600)["status"] == "ok"             # minimum 900
    assert R.scheme_minimum_check(700, 700, 600)["status"] == "below"
    assert R.scheme_minimum_check(700, 1000, 600)["status"] == "unclear"         # invoice below, window above
    assert R.scheme_minimum_check(100, 100, 0)["status"] == "no_history"


def test_k6_free_goods_cap_is_portfolio_wide():
    assert not R.evaluate_scheme_k6_portfolio_cap(250_000, 10_000_000)["exceeds_3pct"]
    r = R.evaluate_scheme_k6_portfolio_cap(350_000, 10_000_000)
    assert r["exceeds_3pct"] and r["requires_cfo_cosign"]


def test_k2_scheme_window_dates():
    assert R.scheme_window_ok(date(2026, 9, 22)) and R.scheme_window_ok(date(2026, 9, 30))
    assert not R.scheme_window_ok(date(2026, 9, 21)) and not R.scheme_window_ok(date(2026, 8, 25))


def test_input_gate_lets_every_real_email_through_and_stops_a_greeting():
    from sankalp.data import get_data
    assert all(R.check_pasted_text(str(b)) is None for b in get_data().emails["body"])   # 30 real emails, 38-368 chars
    assert "Too short" in R.check_pasted_text("hi")
    assert "Too long" in R.check_pasted_text("x" * (C.MAX_TEXT_CHARS + 1))
    assert R.check_pasted_text("x" * C.MIN_TEXT_CHARS) is None                         # the limit itself is allowed


def test_cnf_code_with_the_hyphen_dropped_is_read_as_the_same_cnf():
    assert R.normalise_cnf_code("CFE01") == "CF-E01" and R.normalise_cnf_code(" cf-w01 ") == "CF-W01"
    assert R.normalise_cnf_code("CF-E01") == "CF-E01"
    assert R.normalise_cnf_code("CFX01") == "CFX01" and R.normalise_cnf_code("") == ""    # not a C&F shape: left as written
