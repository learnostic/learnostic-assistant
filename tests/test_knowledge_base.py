import socket

import httpx
import pytest

from app import ingestion, scraper


def _resolve_to(monkeypatch, address: str) -> None:
    monkeypatch.setattr(scraper.socket, "getaddrinfo", lambda host, port: [(socket.AF_INET, 0, 0, "", (address, 0))])


@pytest.mark.parametrize("address", ["127.0.0.1", "10.0.0.5", "169.254.169.254", "192.168.1.1", "::1"])
def test_scraper_blocks_internal_addresses(monkeypatch, address):
    _resolve_to(monkeypatch, address)

    with pytest.raises(scraper.BlockedUrlError):
        scraper.fetch_link_text("http://example.com/page")


def test_scraper_blocks_non_http_schemes():
    with pytest.raises(scraper.BlockedUrlError):
        scraper.fetch_link_text("file:///etc/passwd")


def _serve(monkeypatch, handler) -> None:
    real_client = httpx.Client

    def client(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(scraper.httpx, "Client", client)


def test_scraper_blocks_a_redirect_to_an_internal_address(monkeypatch):
    hosts = {"public.example": "93.184.216.34", "internal.example": "10.0.0.5"}
    monkeypatch.setattr(scraper.socket, "getaddrinfo", lambda host, port: [(socket.AF_INET, 0, 0, "", (hosts[host], 0))])
    _serve(monkeypatch, lambda request: httpx.Response(302, headers={"location": "http://internal.example/secret"}))

    with pytest.raises(scraper.BlockedUrlError):
        scraper.fetch_link_text("http://public.example/page")


def test_scraper_rejects_pages_over_the_size_cap(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    monkeypatch.setattr(scraper, "_MAX_BYTES", 100)
    _serve(monkeypatch, lambda request: httpx.Response(200, content=b"x" * 200))

    with pytest.raises(scraper.BlockedUrlError):
        scraper.fetch_link_text("http://public.example/page")


def test_scraper_returns_page_text(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    html = b"<html><style>p{}</style><script>x()</script><p>Fees are <b>monthly</b>.</p></html>"
    _serve(monkeypatch, lambda request: httpx.Response(200, content=html))

    assert scraper.fetch_link_text("http://public.example/page") == "Fees are monthly ."


class _FakeQdrant:
    def __init__(self):
        self.calls = []

    def collection_exists(self, name):
        return True

    def delete(self, **kwargs):
        self.calls.append("delete")

    def upsert(self, **kwargs):
        self.calls.append("upsert")


def test_failed_embedding_keeps_the_old_chunks(monkeypatch):
    qdrant = _FakeQdrant()
    monkeypatch.setattr(ingestion, "ensure_collection", lambda: None)
    monkeypatch.setattr(ingestion, "get_qdrant_client", lambda: qdrant)

    def failing_embed(text):
        raise RuntimeError("bedrock timeout")

    monkeypatch.setattr(ingestion, "embed_text", failing_embed)

    with pytest.raises(RuntimeError):
        ingestion.ingest_document(1, "doc-1", "Fees", ["Fees are monthly."])

    assert qdrant.calls == []


def test_reingest_replaces_old_chunks_after_embedding(monkeypatch):
    qdrant = _FakeQdrant()
    monkeypatch.setattr(ingestion, "ensure_collection", lambda: None)
    monkeypatch.setattr(ingestion, "get_qdrant_client", lambda: qdrant)
    monkeypatch.setattr(ingestion, "embed_text", lambda text: [0.0] * 1024)

    assert ingestion.ingest_document(1, "doc-1", "Fees", ["Fees are monthly."]) == 1
    assert qdrant.calls == ["delete", "upsert"]
