"""Visitor feedback on an estimate: POST /api/feedback → the owner's e-mail.

Nothing personal is in the code or the page: the recipient and the mail account come from the Space's secrets.
  FEEDBACK_TO      recipient address (the owner's e-mail)
  SMTP_HOST        e.g. smtp.gmail.com
  SMTP_PORT        465 (SSL, default) or 587 (STARTTLS)
  SMTP_USER        the account that sends (for Gmail: the address itself)
  SMTP_PASSWORD    for Gmail an app password (Google account → Security → App passwords), never the login password
  FEEDBACK_FROM    optional sender shown in the mail (default SMTP_USER)
Without them the endpoint still answers 202 and logs the submission (counts only), so the form never breaks;
GET /api/feedback/status says whether e-mail is configured and how many were accepted since start.

Spam: a hidden honeypot field, a minimum time between opening the form and sending, a link limit, length limits,
and per-client (2 per minute, 6 per hour) plus global (200 per day) rate limits, all in memory.
"""
from __future__ import annotations

import logging
import os
import re
import smtplib
import ssl
import threading
import time
from collections import deque
from email.message import EmailMessage
from typing import Literal, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from pydantic import BaseModel, Field

log = logging.getLogger("thaman.feedback")

CITY_NAMES = {"riyadh": "Riyadh", "nyc": "New York City", "jeddah": "Jeddah"}
RATINGS = {"accurate": "Accurate", "too_high": "Too high", "too_low": "Too low", "other": "Other"}
MIN_FILL_MS = 2500
MAX_LINKS = 2
PER_CLIENT = [(60, 2), (3600, 6)]     # (window seconds, max submissions)
GLOBAL_PER_DAY = 200
_URL = re.compile(r"(https?://|www\.)", re.I)


class FeedbackContext(BaseModel):
    """The estimate the feedback is about, as the page showed it."""
    district: Optional[str] = Field(None, max_length=120)
    property_type: Optional[str] = Field(None, max_length=40)
    area: Optional[float] = Field(None, ge=0, le=1e7)
    area_unit: Optional[str] = Field(None, max_length=8)
    prediction: Optional[float] = Field(None, ge=0, le=1e11)
    currency: Optional[str] = Field(None, max_length=8)
    model: Optional[str] = Field(None, max_length=80)
    lat: Optional[float] = Field(None, ge=-90, le=90)
    lon: Optional[float] = Field(None, ge=-180, le=180)


class FeedbackRequest(BaseModel):
    city: Literal["riyadh", "nyc", "jeddah"]
    rating: Literal["accurate", "too_high", "too_low", "other"]
    comment: str = Field("", max_length=1000)
    contact: str = Field("", max_length=120)
    lang: Literal["ar", "en"] = "ar"
    context: FeedbackContext = FeedbackContext()
    website: str = Field("", max_length=200)          # honeypot: hidden from people, bots fill it
    elapsed_ms: int = Field(0, ge=0, le=86_400_000)   # time the form was open before sending


class _Limiter:
    def __init__(self):
        self._lock = threading.Lock()
        self._by_client: dict[str, deque] = {}
        self._all: deque = deque()

    def allow(self, client: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        longest = max(w for w, _ in PER_CLIENT)
        with self._lock:
            while self._all and now - self._all[0] > 86400:
                self._all.popleft()
            q = self._by_client.setdefault(client, deque())
            while q and now - q[0] > longest:
                q.popleft()
            if len(self._all) >= GLOBAL_PER_DAY:
                return False
            if any(sum(1 for t in q if now - t <= w) >= n for w, n in PER_CLIENT):
                return False
            q.append(now)
            self._all.append(now)
            if len(self._by_client) > 5000:   # drop idle clients
                for k in [k for k, v in self._by_client.items() if not v or now - v[-1] > longest]:
                    del self._by_client[k]
            return True

    def reset(self):
        with self._lock:
            self._by_client.clear()
            self._all.clear()


limiter = _Limiter()
_recent: deque = deque(maxlen=200)    # (time, city, rating) of accepted submissions since start


def email_configured() -> bool:
    return all(os.environ.get(k) for k in ("FEEDBACK_TO", "SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD"))


def _client_id(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")   # HF Spaces sit behind a proxy
    return (fwd.split(",")[0].strip() if fwd else "") or (request.client.host if request.client else "unknown")


def compose(fb: FeedbackRequest) -> EmailMessage:
    city = CITY_NAMES[fb.city]
    c = fb.context
    msg = EmailMessage()
    msg["Subject"] = f"THAMAN feedback · {city} · {RATINGS[fb.rating]}" + (f" · {c.district}" if c.district else "")
    msg["To"] = os.environ.get("FEEDBACK_TO", "")
    msg["From"] = os.environ.get("FEEDBACK_FROM") or os.environ.get("SMTP_USER", "")
    if "@" in fb.contact:
        msg["Reply-To"] = fb.contact.strip()
    fmt = lambda v: "—" if v is None or v == "" else (f"{v:,.0f}" if isinstance(v, float) else str(v))
    lines = [
        f"City: {city}",
        f"Rating: {RATINGS[fb.rating]}",
        "",
        "Comment:",
        fb.comment.strip() or "—",
        "",
        f"Contact: {fb.contact.strip() or '—'}",
        "",
        "Estimate",
        f"  City:      {city}",
        f"  District:  {fmt(c.district)}",
        f"  Type:      {fmt(c.property_type)}",
        f"  Area:      {fmt(c.area)} {c.area_unit or ''}".rstrip(),
        f"  Estimate:  {fmt(c.prediction)} {c.currency or ''}".rstrip(),
        f"  Model:     {fmt(c.model)}",
        f"  Location:  {c.lat:.5f}, {c.lon:.5f}" if c.lat is not None and c.lon is not None else "  Location:  —",
        f"  Page language: {fb.lang}",
    ]
    msg.set_content("\n".join(lines))
    return msg


def send(msg: EmailMessage) -> bool:
    host, port = os.environ["SMTP_HOST"], int(os.environ.get("SMTP_PORT", "465"))
    user, password = os.environ["SMTP_USER"], os.environ["SMTP_PASSWORD"]
    try:
        ctx = ssl.create_default_context()
        if port == 465:
            with smtplib.SMTP_SSL(host, port, context=ctx, timeout=20) as s:
                s.login(user, password)
                s.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=20) as s:
                s.starttls(context=ctx)
                s.login(user, password)
                s.send_message(msg)
        return True
    except Exception as e:   # never surface mail errors to the visitor
        log.error("feedback mail failed: %s", type(e).__name__)
        return False


router = APIRouter()


@router.post("/api/feedback", status_code=202)
def post_feedback(fb: FeedbackRequest, request: Request, background: BackgroundTasks):
    # Bots: answer as if accepted, keep nothing.
    if fb.website.strip() or fb.elapsed_ms < MIN_FILL_MS:
        return {"ok": True}
    if len(_URL.findall(fb.comment)) + len(_URL.findall(fb.contact)) > MAX_LINKS:
        raise HTTPException(422, "too many links")
    if not limiter.allow(_client_id(request)):
        raise HTTPException(429, "too many feedback messages, try again later")
    _recent.append((time.time(), fb.city, fb.rating))
    log.info("feedback city=%s rating=%s comment_chars=%d contact=%s", fb.city, fb.rating, len(fb.comment), bool(fb.contact))
    if email_configured():
        background.add_task(send, compose(fb))
    return {"ok": True}


@router.get("/api/feedback/status")
def feedback_status():
    """Counts only (no content): is e-mail delivery configured, how many accepted since start, per city."""
    by_city: dict[str, int] = {}
    for _, city, _ in _recent:
        by_city[CITY_NAMES[city]] = by_city.get(CITY_NAMES[city], 0) + 1
    return {"email_configured": email_configured(), "received_since_start": len(_recent), "by_city": by_city}
