import httpx

from app import mpa_client


def _response(status: int) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("PATCH", "http://laravel.test"))


def test_status_report_retries_until_it_succeeds(monkeypatch):
    calls = []
    outcomes = [httpx.ConnectError("down"), _response(200)]

    def fake_patch(url, **kwargs):
        calls.append((url, kwargs["json"]))
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(mpa_client.httpx, "patch", fake_patch)
    monkeypatch.setattr(mpa_client.time, "sleep", lambda seconds: None)

    mpa_client.update_knowledge_base_status("tutoringclub", "doc-1", "ready")

    assert len(calls) == 2
    assert calls[1] == ("http://laravel.test/t/tutoringclub/internal/knowledge-base/doc-1/status", {"status": "ready"})


def test_status_report_gives_up_after_three_tries(monkeypatch, capsys):
    calls = []

    def failing_patch(url, **kwargs):
        calls.append(url)
        return _response(500)

    monkeypatch.setattr(mpa_client.httpx, "patch", failing_patch)
    monkeypatch.setattr(mpa_client.time, "sleep", lambda seconds: None)

    mpa_client.update_knowledge_base_status("tutoringclub", "doc-1", "failed", "bad pdf")

    assert len(calls) == 3
    assert "after 3 tries" in capsys.readouterr().out
