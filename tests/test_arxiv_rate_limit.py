"""Offline integration tests for arXiv API pagination and throttling."""

from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from src.arxiv_fetcher import ArxivFetcher, RateLimitError, _RateLimitedArxivSession
from src import specialist_agent
from src.chris_agent import CONFIG as CHRIS_CONFIG


def _response(status: int, content: bytes = b"", retry_after: str | None = None):
    response = requests.Response()
    response.status_code = status
    response._content = content
    response._content_consumed = True
    if retry_after is not None:
        response.headers["Retry-After"] = retry_after
    return response


def _feed(paper_id: str, total: int, category: str = "cs.LG") -> bytes:
    return f"""<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom"
          xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
          xmlns:arxiv="http://arxiv.org/schemas/atom">
      <opensearch:totalResults>{total}</opensearch:totalResults>
      <entry>
        <id>https://arxiv.org/abs/{paper_id}</id>
        <title>Paper {paper_id}</title>
        <updated>2026-01-15T00:00:00Z</updated>
        <published>2026-01-15T00:00:00Z</published>
        <summary>A summary.</summary>
        <author><name>Test Author</name></author>
        <arxiv:primary_category term="{category}" />
        <category term="{category}" />
        <link href="https://arxiv.org/pdf/{paper_id}" title="pdf" type="application/pdf" />
      </entry>
    </feed>""".encode()


def _fake_clock(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(_RateLimitedArxivSession, "_next_request_at", 0.0)
    monkeypatch.setattr("src.arxiv_fetcher.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("src.arxiv_fetcher.time.sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    return clock


def test_429_on_later_page_retries_that_page_and_keeps_earlier_papers(monkeypatch):
    clock = _fake_clock(monkeypatch)
    calls = []
    responses = iter([
        _response(200, _feed("2601.00001", 2)),
        _response(429, retry_after="45"),
        _response(200, _feed("2601.00002", 2)),
    ])

    def fake_get(self, url, **kwargs):
        calls.append((parse_qs(urlsplit(url).query)["start"][0], clock[0]))
        return next(responses)

    monkeypatch.setattr(requests.Session, "get", fake_get)
    papers = ArxivFetcher(max_retries=2).fetch_by_category(
        "cs.LG", datetime(2026, 1, 1), datetime(2026, 2, 1), max_results=2
    )

    assert [paper.arxiv_id for paper in papers] == ["2601.00001", "2601.00002"]
    assert calls == [("0", 0.0), ("1", 3.0), ("1", 48.0)]


def test_fetchers_share_request_pacing(monkeypatch):
    clock = _fake_clock(monkeypatch)
    calls = []

    def fake_get(self, url, **kwargs):
        calls.append(clock[0])
        return _response(200, _feed("2601.00001", 1))

    monkeypatch.setattr(requests.Session, "get", fake_get)
    for _ in range(2):
        ArxivFetcher().fetch_by_category(
            "cs.LG", datetime(2026, 1, 1), datetime(2026, 2, 1), max_results=1
        )

    assert calls == [0.0, 3.0]


def test_fetchers_do_not_open_concurrent_api_connections(monkeypatch):
    _fake_clock(monkeypatch)
    first_entered = Event()
    release_first = Event()
    second_entered = Event()

    def fake_get(self, url, **kwargs):
        if url == "first":
            first_entered.set()
            assert release_first.wait(2)
        else:
            second_entered.set()
        return _response(200)

    monkeypatch.setattr(requests.Session, "get", fake_get)
    first = ArxivFetcher()._client._session
    second = ArxivFetcher()._client._session
    with ThreadPoolExecutor(max_workers=2) as pool:
        first_result = pool.submit(first.get, "first")
        assert first_entered.wait(1)
        second_result = pool.submit(second.get, "second")
        try:
            assert not second_entered.wait(0.1)
        finally:
            release_first.set()
        assert first_result.result().status_code == 200
        assert second_result.result().status_code == 200


def test_persistent_429_stops_before_querying_more_categories(monkeypatch):
    clock = _fake_clock(monkeypatch)
    calls = []

    def fake_get(self, url, **kwargs):
        calls.append((url, clock[0]))
        return _response(429)

    monkeypatch.setattr(requests.Session, "get", fake_get)
    fetcher = ArxivFetcher(max_retries=2)
    with pytest.raises(RateLimitError, match="HTTP 429 after 2 retries"):
        fetcher.fetch_multiple_categories(
            ["cs.LG", "cs.AI"], datetime(2026, 1, 1), datetime(2026, 2, 1)
        )

    assert [when for _, when in calls] == [0.0, 30.0, 90.0]
    assert all("cs.LG" in url for url, _ in calls)


def test_specialist_tries_every_category_before_reporting_total_rate_limit(monkeypatch):
    calls = []

    class FakeFetcher:
        def fetch_by_category(self, category, *args):
            calls.append(category)
            raise RateLimitError("arXiv API returned HTTP 429")

    monkeypatch.setattr(specialist_agent, "ArxivFetcher", FakeFetcher)
    result = specialist_agent.fetch_papers(
        CHRIS_CONFIG, "2026-01-01", ["math.PR", "math.ST"], "2026-02-01"
    )

    assert result["status"] == "failure"
    assert result["rows_saved"] == 0
    assert result["csv_path"] is None
    assert result["rate_limited_categories"] == ["math.PR", "math.ST"]
    assert calls == ["math.PR", "math.ST"]


def test_specialist_waits_then_saves_successful_categories_only(monkeypatch, tmp_path):
    clock = _fake_clock(monkeypatch)
    calls = []
    responses = iter([
        _response(429),
        _response(429),
        _response(200, _feed("2601.00001", 1, "math.ST")),
    ])

    def fake_get(self, url, **kwargs):
        calls.append((url, clock[0]))
        return next(responses)

    monkeypatch.setattr(requests.Session, "get", fake_get)
    monkeypatch.setattr(
        specialist_agent, "ArxivFetcher",
        lambda: ArxivFetcher(max_retries=1, rate_limit_retry_delay=10),
    )
    monkeypatch.setenv("ARXIV_FETCH_OUTPUT_DIR", str(tmp_path))

    result = specialist_agent.fetch_papers(
        CHRIS_CONFIG, "2026-01-01", ["math.PR", "math.ST"],
        "2026-02-01", min_threshold=1,
    )

    assert result["status"] == "success"
    assert result["fetched_categories"] == ["math.ST"]
    assert result["rate_limited_categories"] == ["math.PR"]
    assert [when for _, when in calls] == [0.0, 10.0, 30.0]
    assert Path(result["csv_path"]).exists()
    assert "math.ST" in result["csv_path"]
    assert "math.PR" not in result["csv_path"]
