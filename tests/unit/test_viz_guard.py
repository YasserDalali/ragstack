"""The lab has no login, so the guard decides who reaches it: this machine, and no other website."""

import pytest

from ragstack.interfaces.viz.guard import LocalOnly, refusal


def scope(path="/api/reset", client="127.0.0.1", **headers):
    sent = {"host": "localhost:8090", **{k.replace("_", "-"): v for k, v in headers.items()}}
    return {
        "type": "http",
        "path": path,
        "client": (client, 5000) if client else None,
        "headers": [(k.encode(), v.encode()) for k, v in sent.items() if v is not None],
    }


@pytest.mark.parametrize(
    "ok",
    [
        scope(),  # curl
        scope(client="::1", host="[::1]:8090"),
        scope(sec_fetch_site="same-origin", origin="http://localhost:8090"),
        scope(sec_fetch_site="none"),  # typed into the address bar
        scope(path="/graph", sec_fetch_site="cross-site"),  # a link to the page itself; it holds no data
    ],
)
def test_this_machine_gets_in(ok):
    assert refusal(ok) is None


@pytest.mark.parametrize(
    "bad",
    [
        scope(client="192.168.1.20"),
        scope(client=None),
        scope(path="/graph", client="10.0.0.5"),
        scope(host="evil.example:8090"),  # DNS rebinding: its name points at 127.0.0.1
        scope(host=None),
        scope(host="[broken"),
        scope(sec_fetch_site="cross-site"),
        scope(sec_fetch_site="same-site"),  # another app on this machine
        scope(origin="https://evil.example"),  # a browser without Sec-Fetch-Site
        scope(origin="null"),
    ],
)
def test_everyone_else_is_refused(bad):
    assert refusal(bad) is not None


async def test_a_refused_request_never_reaches_the_app():
    reached, sent = [], []

    async def app(scope, receive, send):
        reached.append(scope["path"])

    async def send(message):
        sent.append(message)

    await LocalOnly(app)(scope(sec_fetch_site="cross-site"), None, send)
    assert reached == [] and sent[0]["status"] == 403 and b"detail" in sent[1]["body"]
    await LocalOnly(app)(scope(), None, send)
    assert reached == ["/api/reset"]
