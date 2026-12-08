"""Public-demo mode (CRED_PUBLIC_DEMO=1), the demo chat page, and LLM backend fallback."""

from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient

from cred_support_agent import config, public_demo
from cred_support_agent.agents import crew
from cred_support_agent.api import app
from cred_support_agent.public_demo import RateLimiter, client_key
from cred_support_agent.safety.governance import BudgetExceeded


class Clock:
    def __init__(self, t: float = 1_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def demo(monkeypatch):
    """Public-demo mode with a fresh, tight limiter."""
    monkeypatch.setattr(public_demo, "ENABLED", True)
    monkeypatch.setattr(public_demo, "LIMITER", RateLimiter(2, 3, 100))
    return public_demo


# -- the page and public-demo mode -----------------------------------------------

def test_the_page_is_served_at_the_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "not affiliated" in r.text and "/ask" in r.text


def test_demo_mode_is_off_by_default(client):
    assert public_demo.ENABLED is False
    assert client.get("/logs").status_code == 200


def test_demo_mode_refuses_writes_and_logs(client, demo):
    assert client.get("/logs").status_code == 403
    r = client.post("/add-document", json={"doc_id": "KB-X-1", "topic": "abc", "title": "abc",
                                           "text": "x" * 60})
    assert r.status_code == 403
    assert "turned off" in r.json()["detail"]


def test_demo_mode_rate_limits_questions_per_client(client, demo):
    ask = lambda ip: client.post("/ask", json={"query": "What are the KYC requirements?"},
                                 headers={"X-Forwarded-For": ip})
    assert ask("203.0.113.5").status_code == 200
    assert ask("203.0.113.5").status_code == 200
    r = ask("203.0.113.5")
    assert r.status_code == 429 and "wait" in r.json()["detail"]
    assert ask("203.0.113.6").status_code == 200          # another visitor is unaffected


def test_demo_mode_rate_limits_websocket_turns(client, demo):
    with client.websocket_connect("/ws/chat?session_id=demo-ws") as ws:
        assert ws.receive_json()["type"] == "ready"
        kinds = []
        for _ in range(3):
            ws.send_json({"query": "What are the KYC requirements?"})
            kinds.append(ws.receive_json()["type"])
        assert kinds == ["answer", "answer", "rejected"]


def test_limiter_minute_window_slides():
    clock = Clock()
    lim = RateLimiter(per_minute=2, per_day=100, global_per_day=100, clock=clock)
    assert lim.check("a")[0] and lim.check("a")[0]
    ok, reason = lim.check("a")
    assert not ok and "wait" in reason
    clock.t += 61
    assert lim.check("a")[0]


def test_limiter_daily_and_global_caps_reset_next_day():
    clock = Clock(86400 * 20 + 10)
    lim = RateLimiter(per_minute=100, per_day=2, global_per_day=3, clock=clock)
    assert lim.check("a")[0] and lim.check("a")[0]
    assert "daily limit" in lim.check("a")[1]
    assert lim.check("b")[0]
    assert "daily question limit" in lim.check("c")[1]   # global cap: 3 questions in total
    clock.t += 86400
    assert lim.check("a")[0] and lim.check("c")[0]


def test_client_key_trusts_only_the_proxy_appended_hop():
    assert client_key({"x-forwarded-for": "1.1.1.1, 198.51.100.7"}, "10.0.0.1") == "198.51.100.7"
    assert client_key({}, "10.0.0.1") == "10.0.0.1"
    assert client_key({}, None) == "unknown"


# -- LLM backend fallback -------------------------------------------------------

def test_a_failing_backend_falls_back_and_says_so(monkeypatch):
    real_build = crew.build_llm

    def broken(backend=None, **kw):
        if (backend or config.LLM_BACKEND) == "groq/unreachable":
            raise TimeoutError("model server timed out")
        return real_build(backend, **kw)

    monkeypatch.setattr(config, "LLM_BACKEND", "groq/unreachable")
    monkeypatch.setattr(config, "LLM_FALLBACK", "mock")
    monkeypatch.setattr(crew, "build_llm", broken)
    result = crew.run_crew("What are the KYC requirements?")
    assert result.backend == "mock" and result.fallback_reason == "TimeoutError"
    assert result.response.answer


def test_without_a_fallback_the_failure_surfaces(monkeypatch):
    def broken(backend=None, **kw):
        raise TimeoutError("model server timed out")

    monkeypatch.setattr(config, "LLM_BACKEND", "groq/unreachable")
    monkeypatch.setattr(config, "LLM_FALLBACK", "")
    monkeypatch.setattr(crew, "build_llm", broken)
    with pytest.raises(TimeoutError):
        crew.run_crew("What are the KYC requirements?")


def test_budget_rejections_are_not_retried_on_the_fallback(monkeypatch):
    calls = []

    def over_budget(question, llm, composer_llm, backend):
        calls.append(backend)
        raise BudgetExceeded("over the cap", detail={"reason": "token cap"})

    monkeypatch.setattr(config, "LLM_FALLBACK", "mock")
    monkeypatch.setattr(crew, "_run_crew_once", over_budget)
    with pytest.raises(BudgetExceeded):
        crew.run_crew("What are the KYC requirements?")
    assert calls == [config.LLM_BACKEND]


def test_a_backend_slower_than_the_deadline_falls_back(monkeypatch):
    release = threading.Event()
    real_once = crew._run_crew_once
    real_build = crew.build_llm

    def slow_then_real(question, llm, composer_llm, backend):
        if backend == "groq/slow":
            release.wait(5)  # stands in for a model stuck in retries
        return real_once(question, llm, composer_llm, backend)

    monkeypatch.setattr(config, "LLM_BACKEND", "groq/slow")
    monkeypatch.setattr(config, "LLM_FALLBACK", "mock")
    monkeypatch.setattr(config, "LLM_DEADLINE_S", 0.5)
    monkeypatch.setattr(crew, "build_llm", lambda backend=None, **kw: real_build("mock", **kw))
    monkeypatch.setattr(crew, "_run_crew_once", slow_then_real)
    try:
        result = crew.run_crew("What are the KYC requirements?")
    finally:
        release.set()
    assert result.backend == "mock" and result.fallback_reason == "DeadlineExceeded"


def test_the_answer_names_its_backend(client):
    body = client.post("/ask", json={"query": "What are the KYC requirements?", "session_id": "backend-name"}).json()
    assert body["llm_backend"] == "mock" and body["fallback_reason"] is None


# -- security headers -------------------------------------------------------------

def test_every_response_carries_security_headers(client):
    for path in ("/health", "/governance", "/"):
        h = client.get(path).headers
        assert h["x-content-type-options"] == "nosniff" and h["x-frame-options"] == "DENY"
        assert "camera=()" in h["permissions-policy"]


def test_the_page_has_a_strict_content_security_policy(client):
    csp = client.get("/").headers["content-security-policy"]
    assert "default-src 'none'" in csp and "connect-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert "content-security-policy" not in client.get("/health").headers  # the API and /docs keep their defaults
