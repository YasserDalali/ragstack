"""Who may talk to the lab. It has no login and shows every document to whoever asks, so it answers only the
person at this machine: not the network, and not another website that is open in their browser."""

from __future__ import annotations

import ipaddress
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any
from urllib.parse import urlsplit

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]
App = Callable[[Scope, Receive, Send], Awaitable[None]]


def _is_local(host: str | None) -> bool:
    if host == "localhost":
        return True
    try:
        return host is not None and ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def refusal(scope: Scope) -> str | None:
    """Why this request is refused, or None to let it through."""
    if not _is_local((scope.get("client") or (None,))[0]):
        return "the lab only answers this machine"
    headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
    try:
        host = urlsplit(f"//{headers.get('host', '')}").hostname
        origin = urlsplit(headers["origin"]).hostname if "origin" in headers else "localhost"
    except ValueError:
        host = origin = None
    if not _is_local(host):  # a website whose name was pointed at 127.0.0.1 still sends its own name
        return "open the lab at http://localhost"
    # "none" is an address typed by hand. Another port of this machine is "same-site", so it is out too.
    own_page = headers.get("sec-fetch-site", "none") in {"same-origin", "none"} and _is_local(origin)
    if scope["path"].startswith("/api/") and not own_page:
        return "the lab does not answer other websites"
    return None


class LocalOnly:
    def __init__(self, app: App) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and (reason := refusal(scope)) is not None:
            body = f'{{"detail": "{reason}"}}'.encode()
            headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
            await send({"type": "http.response.start", "status": 403, "headers": headers})
            await send({"type": "http.response.body", "body": body})
            return
        await self.app(scope, receive, send)
