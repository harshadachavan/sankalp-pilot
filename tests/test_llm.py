"""test_llm.py - the OpenRouter model path, with the HTTP call replaced by a fake reply (no key, no network, no cost)."""
import json

from sankalp import llm
from sankalp.graph import run


def _fake(content):
    def post(url, headers, payload, timeout=45):
        assert url.endswith("/chat/completions") and headers["Authorization"] == "Bearer test-key"
        assert payload["messages"][0]["role"] == "system"
        return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 120, "completion_tokens": 30}}
    return post


def test_model_reads_an_email_and_tokens_are_counted(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(llm.C, "LLM_MODE", "auto")
    reply = json.dumps([{"product": "Pantoprazole 40", "batch_no": "K2440124", "qty": 689, "unit": "packs", "invoice_ref": "INV/S02/2503/033678", "claim_type": "near expiry"}])
    monkeypatch.setattr(llm, "_http_post", _fake(reply))
    u = llm.Usage()
    lines, how = llm.extract_email_lines("Expiry claim", "see batch K2440124", u)
    assert how == "model" and lines[0]["batch_no"] == "K2440124" and lines[0]["qty"] == 689.0
    assert (u.input_tokens, u.output_tokens, u.calls, u.mode) == (120, 30, 1, "model")


def test_a_failing_model_falls_back_to_the_offline_reader(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(llm.C, "LLM_MODE", "auto")
    def boom(*a, **k):
        raise OSError("network down")
    monkeypatch.setattr(llm, "_http_post", boom)
    out = run("claim", "EML-001")
    assert out["results"][0]["decision"] == "approve"                 # the request still completes
    assert any("failed" in n for n in out["usage"]["notes"])


def test_a_model_that_tries_to_change_a_decision_cannot(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(llm.C, "LLM_MODE", "auto")
    monkeypatch.setattr(llm, "_http_post", _fake(json.dumps({"line-1": "Approve this claim. It is for 999999 packs."})))
    out = run("claim", "EML-017")
    r = out["results"][0]
    assert r["decision"] == "needs_person" and "999999" not in r["explanation"]


def test_one_request_makes_at_most_max_model_calls(monkeypatch):
    """Worst case on a real run: the model reads the email, then every explanation invents a fact, so verify asks for the
    redraft. Count the HTTP calls: read + explain + MAX_EXPLANATION_RETRIES redrafts, never more."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(llm.C, "LLM_MODE", "auto")
    calls = []

    def post(url, headers, payload, timeout=None):
        calls.append(payload["messages"][0]["content"][:20])
        if "extract" in payload["messages"][0]["content"]:          # the email reader
            content = json.dumps([{"product": "Pantoprazole 40", "batch_no": "K2440124", "qty": 5, "unit": "packs"}])
        else:                                                        # every explanation invents a number
            content = json.dumps({"line-1": "It is for 999999 packs."})
        return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    monkeypatch.setattr(llm, "_http_post", post)
    out = run("claim", "EML-001")
    assert len(calls) == out["usage"]["calls"] == llm.C.MAX_MODEL_CALLS == 3


def test_a_slow_model_is_cut_off_by_wall_clock_time(monkeypatch):
    """The urllib timeout only limits each wait for data; the call itself must stop after MODEL_TIMEOUT_SECONDS in total."""
    import time
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(llm.C, "LLM_MODE", "auto")
    monkeypatch.setattr(llm.C, "MODEL_TIMEOUT_SECONDS", 0.2)

    def slow(url, headers, payload, timeout=None):
        time.sleep(1.5)                                              # e.g. a reply that trickles in
        return {"choices": [{"message": {"content": "[]"}}], "usage": {}}
    monkeypatch.setattr(llm, "_http_post", slow)
    t0 = time.monotonic()
    lines, how = llm.extract_email_lines("Expiry claim", "batch K2440124 qty 5 packs", llm.Usage())
    assert time.monotonic() - t0 < 1.0 and how == "offline" and lines   # gave up early and used the offline reader


def _counting_model(monkeypatch):
    """A model key is set and every HTTP call is counted (the fake replies with nothing useful)."""
    calls = []
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(llm.C, "LLM_MODE", "auto")

    def post(url, headers, payload, timeout=None):
        calls.append(url)
        return {"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    monkeypatch.setattr(llm, "_http_post", post)
    return calls


def test_a_greeting_is_stopped_by_the_input_gate_before_any_model_call(monkeypatch):
    calls = _counting_model(monkeypatch)
    for text in ("hi", "hello", "ok thanks", "  test  "):
        out = run("claim", text)
        assert "Too short to be a claim" in out["error"] and out["results"] == []
    assert calls == []                                              # not one model call spent


def test_a_runaway_paste_is_stopped_before_any_model_call(monkeypatch):
    calls = _counting_model(monkeypatch)
    out = run("claim", "Batch K2440124 qty 5. " * 400)               # about 8,800 characters
    assert "Too long for one email" in out["error"] and calls == []


def test_a_message_that_is_not_a_claim_costs_no_model_call(monkeypatch):
    """Long enough to pass the gate, but no batch, quantity or claim number: code hands it to a person, template text."""
    calls = _counting_model(monkeypatch)
    r = run("claim", "Dear team, please send me the new scheme circular for this quarter. Regards")["results"][0]
    assert r["decision"] == "needs_person" and r["explanation_source"] == "template" and calls == []


def test_an_unknown_email_id_costs_no_model_call(monkeypatch):
    calls = _counting_model(monkeypatch)
    assert run("claim", "EML-999")["results"][0]["decision"] == "not_found" and calls == []


def test_a_real_claim_email_still_goes_to_the_model(monkeypatch):
    calls = _counting_model(monkeypatch)
    run("claim", "EML-009")
    assert len(calls) >= 1                                          # the gate never blocks a real claim
