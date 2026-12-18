"""Visitor feedback: POST /api/feedback → owner's e-mail from secrets; spam and rate limits; no address in the code."""
import re
from pathlib import Path

import pytest

import api.feedback as fb

ROOT = Path(__file__).resolve().parents[1]
SECRETS = {"FEEDBACK_TO": "owner@example.com", "SMTP_HOST": "smtp.example.com", "SMTP_USER": "bot@example.com",
           "SMTP_PASSWORD": "x"}
GOOD = {"city": "riyadh", "rating": "too_high", "comment": "الشقق هنا أرخص", "contact": "me@example.org", "lang": "ar",
        "elapsed_ms": 9000, "website": "",
        "context": {"district": "الورود", "property_type": "villa", "area": 300, "area_unit": "m2",
                    "prediction": 2722500, "currency": "SAR", "model": "riyadh_v18", "lat": 24.7136, "lon": 46.6753}}


@pytest.fixture
def sent(monkeypatch):
    fb.limiter.reset()
    out = []
    monkeypatch.setattr(fb, "send", lambda msg: out.append(msg) or True)
    for k, v in SECRETS.items():
        monkeypatch.setenv(k, v)
    return out


def test_feedback_mails_owner_with_estimate_inputs(client, sent):
    r = client.post("/api/feedback", json=GOOD)
    assert r.status_code == 202, r.text
    assert len(sent) == 1
    m = sent[0]
    body = m.get_content()
    assert m["To"] == "owner@example.com" and m["Reply-To"] == "me@example.org"
    assert "Riyadh" in m["Subject"] and "Too high" in m["Subject"] and "الورود" in m["Subject"]
    for s in ["City: Riyadh", "District:  الورود", "Type:      villa", "Area:      300 m2", "2,722,500 SAR", "الشقق هنا أرخص"]:
        assert s in body, s
    st = client.get("/api/feedback/status").json()
    assert st["email_configured"] is True and st["by_city"].get("Riyadh", 0) >= 1


@pytest.mark.parametrize("bad", [{"website": "http://spam.example"}, {"elapsed_ms": 300}])
def test_bots_are_dropped_silently(client, sent, bad):
    r = client.post("/api/feedback", json={**GOOD, **bad})
    assert r.status_code == 202 and sent == []


def test_rate_limit_and_link_limit(client, sent):
    codes = [client.post("/api/feedback", json=GOOD).status_code for _ in range(3)]
    assert codes == [202, 202, 429]
    fb.limiter.reset()
    spam = {**GOOD, "comment": "http://a.example http://b.example http://c.example"}
    assert client.post("/api/feedback", json=spam).status_code == 422
    assert client.post("/api/feedback", json={**GOOD, "comment": "x" * 1001}).status_code == 422
    assert client.post("/api/feedback", json={**GOOD, "city": "dubai"}).status_code == 422


def test_without_secrets_accepts_but_does_not_mail(client, sent, monkeypatch):
    monkeypatch.delenv("SMTP_PASSWORD")
    assert client.post("/api/feedback", json=GOOD).status_code == 202
    assert sent == [] and client.get("/api/feedback/status").json()["email_configured"] is False


def test_no_mail_address_in_code_or_page():
    """The recipient lives only in the Space secrets (FEEDBACK_TO), not in the feedback code or its strings."""
    addr = re.compile(r"[A-Za-z0-9._%+-]+@(gmail|hotmail|outlook|yahoo|icloud|uqu)\.[a-z.]+", re.I)
    files = [ROOT / "api/feedback.py", ROOT / "frontend/app/feedback-form.js", ROOT / "frontend/app/main.js",
             ROOT / "frontend/shared/ui/result.js", *ROOT.glob("frontend/shared/i18n/*.json")]
    hits = [str(p.relative_to(ROOT)) for p in files if addr.search(p.read_text(encoding="utf-8"))]
    assert hits == []


@pytest.mark.parametrize("port,cls", [("465", "SMTP_SSL"), ("587", "SMTP")])
def test_send_logs_in_and_sends(monkeypatch, port, cls):
    calls = []

    class FakeSMTP:
        def __init__(self, host, p, **kw): calls.append(("open", host, p))
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def starttls(self, **kw): calls.append(("starttls",))
        def login(self, u, pw): calls.append(("login", u))
        def send_message(self, m): calls.append(("send", m["To"]))

    monkeypatch.setattr(fb.smtplib, cls, FakeSMTP)
    for k, v in {**SECRETS, "SMTP_PORT": port}.items():
        monkeypatch.setenv(k, v)
    assert fb.send(fb.compose(fb.FeedbackRequest(**GOOD))) is True
    assert ("login", "bot@example.com") in calls and ("send", "owner@example.com") in calls
    assert (("starttls",) in calls) == (port == "587")
