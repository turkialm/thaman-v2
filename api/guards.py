"""Request guards (pure ASGI middleware): a body-size cap and a simple per-client rate limit.

BodyLimit: a request body over `max_bytes` gets 413 before any route parses it (a 50-row batch is ~20 KB; the cap
is 1 MB). The body is read once, then replayed to the app.

RateLimit: sliding one-minute window per client for POST requests (predictions, batches) and the routes that call
outside services (`/market/comps`). Off unless THAMAN_RATE_LIMIT (requests per minute) is set: the Space sets it in
the Dockerfile; local scripts that replay thousands of deeds through TestClient (point-in-time scores, monitor)
run without it. The client is the last X-Forwarded-For hop (the one the Space's own proxy adds), else the socket.
"""
from __future__ import annotations

import json
import os
import time
from collections import OrderedDict, deque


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

    def _client(self, scope) -> str:
        for k, v in scope.get("headers") or []:
            if k == b"x-forwarded-for":
                return v.decode("latin-1").split(",")[-1].strip()
        c = scope.get("client")
        return c[0] if c else "?"

    async def __call__(self, scope, receive, send):
        if (self.limit <= 0 or scope["type"] != "http"
                or not (scope["method"] == "POST" or scope["path"] in self.LIMITED_GET)):
            return await self.app(scope, receive, send)
        now, key = time.monotonic(), self._client(scope)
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
