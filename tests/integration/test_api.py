import time

import pytest
from fastapi.testclient import TestClient

from ragstack.interfaces.api.app import create_app

pytestmark = pytest.mark.integration


def wait_for_document(client, headers, document_id: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        listed = client.get("/v1/documents", headers=headers).json()
        if any(d["id"] == document_id for d in listed):
            return
        time.sleep(0.05)
    raise AssertionError(f"the ingest job never stored {document_id}")


def test_api_flow(container, tenant, corpus_dir):
    container.settings.api_key = "secret"
    app = create_app(container.settings, container)
    auth = {"Authorization": "Bearer secret", "X-Tenant-Id": tenant}
    with TestClient(app) as client:
        assert client.get("/health").json()["llm"] == "scripted"
        assert (
            client.post("/v1/ask", json={"question": "x"}, headers={"X-User-Id": "alice"}).status_code == 401
        )

        path = corpus_dir / "public" / "employee-handbook.md"
        r = client.post(
            "/v1/documents",
            params={"everyone": "true"},
            headers={**auth, "X-User-Id": "admin"},
            files={"file": (path.name, path.read_bytes(), "text/markdown")},
        )
        assert r.status_code == 202
        doc_id = r.json()["document_id"]
        assert r.json()["source_name"] == path.name
        wait_for_document(client, {**auth, "X-User-Id": "admin"}, doc_id)

        r = client.post(
            "/v1/ask",
            json={"question": "How many days per week can I work remotely?"},
            headers={**auth, "X-User-Id": "dave"},
        )
        body = r.json()
        assert r.status_code == 200 and not body["answer"]["refused"] and body["answer"]["citations"]
        assert body["evidence"][0]["source_name"] == "employee-handbook.md"

        assert (
            client.get(f"/v1/documents/{doc_id}/exposures", headers={**auth, "X-User-Id": "admin"}).json()[0][
                "user_id"
            ]
            == "dave"
        )
        assert (
            client.delete(f"/v1/documents/{doc_id}", headers={**auth, "X-User-Id": "admin"}).status_code
            == 204
        )
        assert (
            client.delete(f"/v1/documents/{doc_id}", headers={**auth, "X-User-Id": "admin"}).status_code
            == 404
        )


def test_an_upload_over_the_size_limit_never_becomes_a_job(container, tenant, corpus_dir):
    container.settings.max_upload_bytes = 10
    app = create_app(container.settings, container)
    auth = {"X-Tenant-Id": tenant, "X-User-Id": "admin"}
    path = corpus_dir / "public" / "employee-handbook.md"
    with TestClient(app) as client:
        r = client.post("/v1/documents", headers=auth, files={"file": (path.name, path.read_bytes())})
        assert r.status_code == 413
