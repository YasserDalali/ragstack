"""The live view serves each user only their own graph."""

import httpx
import pytest

from ragstack.interfaces.viz.app import create_app
from tests.integration.test_graph_acl import graph_container, world  # noqa: F401

pytestmark = pytest.mark.integration


@pytest.fixture
async def client(graph_container):  # noqa: F811
    transport = httpx.ASGITransport(app=create_app(graph_container))
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        yield c


async def test_graph_endpoint_hides_what_the_user_cannot_read(client, tenant, world):  # noqa: F811
    alice = (await client.get("/api/graph", params={"tenant": tenant, "user": "alice"})).json()
    carol = (await client.get("/api/graph", params={"tenant": tenant, "user": "carol"})).json()
    assert "Paris" not in {n["label"] for n in alice["nodes"]}
    assert "Paris" in {n["label"] for n in carol["nodes"]}
    assert {"fact", "mention"} <= {e["kind"] for e in carol["edges"]}


async def test_users_endpoint_lists_groups(client, tenant, world):  # noqa: F811
    users = {u["id"]: u["groups"] for u in (await client.get("/api/users", params={"tenant": tenant})).json()}
    assert users == {"alice": [], "carol": ["hr"]}
