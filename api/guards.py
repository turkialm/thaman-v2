"""Request guards (pure ASGI middleware): a body-size cap and a simple per-client rate limit.

BodyLimit: a request body over `max_bytes` gets 413 before any route parses it (a 50-row batch is ~20 KB; the cap
is 1 MB). The body is read once, then replayed to the app.

RateLimit: sliding one-minute window per client for POST requests (predictions, batches) and the routes that call
outside services (`/market/comps`). Off unless THAMAN_RATE_LIMIT (requests per minute) is set: the Space sets it in
the Dockerfile; local scripts that replay thousands of deeds through TestClient (point-in-time scores, monitor)
run without it.

Who is the client (L-50): the live check of 2026-12-23 showed the last X-Forwarded-For hop is the Space proxy's, not
the visitor's, so every visitor shared one counter (a burst from one address returned 429 to a request from
another). Hugging Face does not document its proxy chain, so `client_ip` does not guess a position: it walks the
X-Forwarded-For hops from the right (the hops our own infrastructure appended), skips addresses that are not
public (private, loopback, link-local, shared/CGNAT, reserved) and any in THAMAN_TRUSTED_PROXIES (comma list of
CIDRs, for a proxy with a public address), and takes the first public address left. With no forwarded header the
socket peer is the client if it is public. Anything else (no public hop, a malformed hop) is "unknown", and an
unknown client is not rate-limited: a limiter that cannot tell visitors apart must not block all of them.
Hops left of the first public one are never read (a client can write anything there).
The first limited request logs the header's shape once, with each hop as public / internal / trusted / invalid and
no address, so the Space log shows the real chain.
"""
from __future__ import annotations

import ipaddress
import json
import logging
import os
import time
from collections import OrderedDict, deque

_log = logging.getLogger("thaman")


def _trusted(env: str | None = None) -> list:
    raw = os.environ.get("THAMAN_TRUSTED_PROXIES", "") if env is None else env
    return [ipaddress.ip_network(c.strip(), strict=False) for c in raw.split(",") if c.strip()]


def _parse_ip(text: str):
    """An address from one hop: bare IPv4/IPv6, 'v4:port' or '[v6]:port'. None if it is not an address."""
    t = text.strip().strip('"')
    if t.startswith("["):
        t = t[1:t.find("]")] if "]" in t else ""
    elif t.count(":") == 1:
        t = t.split(":")[0]
    try:
        ip = ipaddress.ip_address(t)
    except ValueError:
        return None
    return ip.ipv4_mapped or ip if isinstance(ip, ipaddress.IPv6Address) else ip


def _hop_class(ip, trusted) -> str:
    if ip is None:
        return "invalid"
    if any(ip in n for n in trusted):
        return "trusted"
    return "public" if ip.is_global else "internal"


def client_ip(scope, trusted=None) -> str | None:
    """The visitor's address, or None when it cannot be told apart from a proxy (see the module note)."""
    trusted = _trusted() if trusted is None else trusted
    hops = []
    for k, v in scope.get("headers") or []:
        if k == b"x-forwarded-for":
            hops += [h for h in v.decode("latin-1").split(",") if h.strip()]
    if not hops:
        c = scope.get("client")
        ip = _parse_ip(c[0]) if c else None
        return str(ip) if ip is not None and _hop_class(ip, trusted) == "public" else None
    for h in reversed(hops):
        ip = _parse_ip(h)
        cls = _hop_class(ip, trusted)
        if cls == "public":
            return str(ip)
        if cls == "invalid":
            return None
    return None


def header_shape(scope, trusted=None) -> str:
    """The forwarded chain without addresses, e.g. 'xff=[public,internal] socket=internal'."""
    trusted = _trusted() if trusted is None else trusted
    hops = []
    for k, v in scope.get("headers") or []:
        if k == b"x-forwarded-for":
            hops += [h for h in v.decode("latin-1").split(",") if h.strip()]
    c = scope.get("client")
    sock = _hop_class(_parse_ip(c[0]) if c else None, trusted)
    extra = [k.decode("latin-1") for k, _ in scope.get("headers") or [] if k in (b"x-real-ip", b"forwarded",
                                                                                 b"cf-connecting-ip", b"true-client-ip")]
    return (f"xff=[{','.join(_hop_class(_parse_ip(h), trusted) for h in hops)}] socket={sock}"
            + (f" also={','.join(sorted(set(extra)))}" if extra else ""))


async def _reply(send, status: int, detail: str, extra: list | None = None) -> None:
    body = json.dumps({"detail": detail}).encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())] + (extra or [])
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class BodyLimit:
    def __init__(self, app, max_bytes: int = 1_000_000):
        self.app, self.max = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH"):
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers") or [])
        try:
            declared = int(headers.get(b"content-length", b"0") or 0)
        except ValueError:
            return await _reply(send, 400, "Invalid Content-Length.")
        if declared > self.max:
            return await _reply(send, 413, f"Request body over {self.max // 1000} KB.")
        chunks, size = [], 0
        while True:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                return
            chunk = msg.get("body", b"")
            size += len(chunk)
            if size > self.max:
                return await _reply(send, 413, f"Request body over {self.max // 1000} KB.")
            chunks.append(chunk)
            if not msg.get("more_body"):
                break
        body, sent = b"".join(chunks), False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        return await self.app(scope, replay, send)


class RateLimit:
    LIMITED_GET = ("/market/comps",)

    def __init__(self, app, per_minute: int | None = None, max_clients: int = 10_000):
        if per_minute is None:
            per_minute = int(os.environ.get("THAMAN_RATE_LIMIT", "0") or 0)
        self.app, self.limit, self.max_clients = app, per_minute, max_clients
        self.hits: OrderedDict[str, deque] = OrderedDict()
        self.trusted = _trusted()
        self.unknown = 0                         # requests let through because the client could not be told apart
        self._shape_logged = False

    async def __call__(self, scope, receive, send):
        if (self.limit <= 0 or scope["type"] != "http"
                or not (scope["method"] == "POST" or scope["path"] in self.LIMITED_GET)):
            return await self.app(scope, receive, send)
        if not self._shape_logged:
            self._shape_logged = True
            _log.warning("rate limit: forwarded header shape %s", header_shape(scope, self.trusted))
        key = client_ip(scope, self.trusted)
        if key is None:                          # cannot tell visitors apart: never block all of them
            self.unknown += 1
            return await self.app(scope, receive, send)
        now = time.monotonic()
        q = self.hits.pop(key, None) or deque()
        while q and now - q[0] > 60:
            q.popleft()
        self.hits[key] = q                       # most recent client last; the oldest are dropped first
        while len(self.hits) > self.max_clients:
            self.hits.popitem(last=False)
        if len(q) >= self.limit:
            retry = max(1, int(60 - (now - q[0])) + 1)
            return await _reply(send, 429, "Too many requests; try again shortly.",
                                [(b"retry-after", str(retry).encode())])
        q.append(now)
        return await self.app(scope, receive, send)
