"""web.search / web.fetch tools: MockTransport + injected DNS resolver.

HTTP is exercised through httpx.MockTransport passed via ToolContext.extras
(the host seam in web.py), and SSRF DNS checks through an injected
``host_resolver`` mapping hostnames to fixed IPs — no real network/DNS.
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.services.agent.tools.catalog.web import (
    WebFetchArgs,
    WebSearchArgs,
    register_web_tools,
    web_fetch_handler,
    web_search_handler,
)
from app.config.settings import settings
from app.services.agent.tools.contract import ToolContext, ToolMode

PUBLIC_IP = "93.184.216.34"  # example.com's well-known public address


def _ctx(transport, resolver=None):
    extras = {"web_transport": transport}
    if resolver is not None:
        extras["host_resolver"] = resolver
    return ToolContext(extras=extras)


def _public_resolver(mapping):
    async def resolve(host, port):
        return [mapping[host]]

    return resolve


# --------------------------------------------------------------------------
# registration / hints
# --------------------------------------------------------------------------

def test_register_web_tools_hints():
    registered = {}
    register_web_tools(lambda td: registered.__setitem__(td.name, td))
    assert set(registered) == {"web.search", "web.fetch"}
    for td in registered.values():
        assert td.mode == ToolMode.MODEL_CALLABLE
        assert td.concurrency_safe is True
        assert td.phase == "exploration"
        assert td.when_to_use and td.guideline and td.note and td.input_format
    assert registered["web.search"].when_to_use.startswith("Use for current/external")
    assert registered["web.fetch"].when_to_use.startswith("Use to read the full content")


# --------------------------------------------------------------------------
# web.search
# --------------------------------------------------------------------------

@pytest.mark.anyio
async def test_search_merges_multiple_queries(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key-not-real")
    seen_bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_bodies.append(body)
        assert request.headers["authorization"] == "Bearer test-key-not-real"
        assert str(request.url) == "https://api.tavily.com/search"
        q = body["query"]
        return httpx.Response(200, json={"results": [
            {"title": f"Title {q}", "url": f"https://example.com/{q}",
             "content": f"Snippet for {q} " + "x" * 600},
        ]})

    transport = httpx.MockTransport(handler)
    result = await web_search_handler(
        _ctx(transport),
        WebSearchArgs(queries=["alpha news", "beta price"], max_results=3),
    )
    assert result.success is True
    assert [b["query"] for b in seen_bodies] == ["alpha news", "beta price"]
    assert all(b["include_answer"] is False and b["max_results"] == 3 for b in seen_bodies)
    assert len(result.sources) == 2
    for src, q in zip(result.sources, ["alpha news", "beta price"]):
        assert src["url"] == f"https://example.com/{q}"
        assert src["title"] == f"Title {q}"
        assert src["query"] == q
        assert len(src["snippet"]) == 500  # capped
    assert "https://example.com/alpha news" in result.content
    assert result.metadata["count"] == 2
    assert result.metadata["errors"] == []


@pytest.mark.anyio
async def test_search_without_key_is_not_configured(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    monkeypatch.setattr(settings, "TAVILY_API_KEY", "")
    monkeypatch.setattr(settings, "BRAVE_API_KEY", "")

    def handler(request):  # pragma: no cover - must never be called
        raise AssertionError("HTTP must not be called without a key")

    result = await web_search_handler(
        _ctx(httpx.MockTransport(handler)), WebSearchArgs(queries=["anything"])
    )
    assert result.success is False
    assert "web search is not configured" in result.content
    assert result.metadata["error_type"] == "not_configured"


@pytest.mark.anyio
async def test_search_partial_failure_keeps_other_queries(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key-not-real")

    def handler(request: httpx.Request) -> httpx.Response:
        q = json.loads(request.content)["query"]
        if q == "boom":
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, json={"results": [
            {"title": "OK", "url": "https://example.com/ok", "content": "fine"},
        ]})

    result = await web_search_handler(
        _ctx(httpx.MockTransport(handler)),
        WebSearchArgs(queries=["boom", "good query"]),
    )
    assert result.success is True
    assert len(result.sources) == 1
    assert result.sources[0]["query"] == "good query"
    assert result.metadata["errors"][0]["query"] == "boom"
    assert "ConnectError" in result.metadata["errors"][0]["error"]


@pytest.mark.anyio
async def test_search_all_fail_is_failure(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key-not-real")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="provider down")

    result = await web_search_handler(
        _ctx(httpx.MockTransport(handler)), WebSearchArgs(queries=["q1", "q2"])
    )
    assert result.success is False
    assert result.sources == []
    assert {e["query"] for e in result.metadata["errors"]} == {"q1", "q2"}


def test_search_args_validation():
    with pytest.raises(Exception):
        WebSearchArgs(queries=[])
    with pytest.raises(Exception):
        WebSearchArgs(queries=["ok"] * 6)
    with pytest.raises(Exception):
        WebSearchArgs(queries=["x" * 301])
    with pytest.raises(Exception):
        WebSearchArgs(queries=["ok"], max_results=11)


# --------------------------------------------------------------------------
# web.fetch: HTML->text + caps
# --------------------------------------------------------------------------

HTML = """<html><head><title>  Example   Title </title>
<style>.x{color:red}</style><script>evil()</script></head>
<body><h1>Heading</h1><p>Hello <b>brave</b> world.</p>
<script>track()</script><p>Second paragraph.</p></body></html>"""


@pytest.mark.anyio
async def test_fetch_html_to_text_and_char_cap():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, text=HTML)

    ctx = _ctx(httpx.MockTransport(handler), _public_resolver({"example.com": PUBLIC_IP}))
    result = await web_fetch_handler(ctx, WebFetchArgs(url="https://example.com/page", max_chars=40))
    assert result.success is True
    assert "Hello brave world." in result.content or result.content.startswith("Heading")
    assert "evil()" not in result.content and "track()" not in result.content
    assert "color:red" not in result.content  # <style> dropped
    assert len(result.content) <= 40
    assert result.metadata["truncated"] is True
    assert result.metadata["title"] == "Example Title"
    assert result.sources[0]["url"] == "https://example.com/page"


@pytest.mark.anyio
async def test_fetch_rejects_non_text_content_type():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF-1.4")

    ctx = _ctx(httpx.MockTransport(handler), _public_resolver({"example.com": PUBLIC_IP}))
    result = await web_fetch_handler(ctx, WebFetchArgs(url="https://example.com/doc.pdf"))
    assert result.success is False
    assert "content-type" in result.content


# --------------------------------------------------------------------------
# web.fetch: SSRF guards
# --------------------------------------------------------------------------

@pytest.mark.anyio
async def test_fetch_blocks_localhost_and_private_ip_literals():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        calls.append(request)
        return httpx.Response(200, text="secret")

    transport = httpx.MockTransport(handler)
    for url in [
        "http://localhost/admin",
        "http://127.0.0.1/admin",
        "http://10.0.0.5/internal",
        "http://192.168.1.1/router",
        "http://172.16.0.9/x",
        "http://[::1]/x",
        "http://0.0.0.0/x",
        "http://169.254.169.254/latest/meta-data",  # cloud metadata (link-local)
    ]:
        result = await web_fetch_handler(_ctx(transport), WebFetchArgs(url=url))
        assert result.success is False, url
        assert "blocked" in result.content, url
    assert calls == []


@pytest.mark.anyio
async def test_fetch_blocks_hostname_resolving_to_private():
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("must not fetch a private-resolving host")

    resolver = _public_resolver({"sneaky.example.com": "10.1.2.3"})
    result = await web_fetch_handler(
        _ctx(httpx.MockTransport(handler), resolver),
        WebFetchArgs(url="http://sneaky.example.com/"),
    )
    assert result.success is False
    assert "non-public" in result.content


@pytest.mark.anyio
async def test_fetch_blocks_redirect_to_private():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "jump.example.com" in str(request.url):
            return httpx.Response(302, headers={"location": "http://127.0.0.1/secret"})
        return httpx.Response(200, text="secret")  # pragma: no cover

    resolver = _public_resolver({"jump.example.com": PUBLIC_IP})
    result = await web_fetch_handler(
        _ctx(httpx.MockTransport(handler), resolver),
        WebFetchArgs(url="http://jump.example.com/start"),
    )
    assert result.success is False
    # Cross-origin redirects are refused before the private hop is even
    # considered (stricter than the old SSRF-only check on the target).
    assert result.metadata["error_type"] == "cross_origin_redirect"
    assert len(calls) == 1  # second (private) hop never requested


@pytest.mark.anyio
async def test_fetch_blocks_bad_scheme_and_credentials():
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("must not fetch")

    transport = httpx.MockTransport(handler)
    for url in ["file:///etc/passwd", "ftp://example.com/x", "gopher://example.com/x",
                "https://user:pass@example.com/x"]:
        result = await web_fetch_handler(
            _ctx(transport, _public_resolver({"example.com": PUBLIC_IP})),
            WebFetchArgs(url=url),
        )
        assert result.success is False, url
        assert "blocked" in result.content, url


@pytest.mark.anyio
async def test_search_brave_provider_mapping_and_dedupe(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("BRAVE_API_KEY", "brave-test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith("https://api.search.brave.com/")
        assert request.headers["x-subscription-token"] == "brave-test-key"
        q = request.url.params["q"]
        return httpx.Response(200, json={"web": {"results": [
            {"title": "Shared", "url": "https://example.com/shared",
             "description": f"About {q}", "page_age": "2026-01-15T00:00:00"},
            {"title": f"Only {q}", "url": f"https://example.com/{q}",
             "description": f"Unique to {q}"},
        ]}})

    result = await web_search_handler(
        _ctx(httpx.MockTransport(handler)),
        WebSearchArgs(queries=["alpha", "beta"], max_results=5),
    )
    assert result.success is True
    assert result.metadata["providers"] == ["brave"]
    urls = [s["url"] for s in result.sources]
    assert urls.count("https://example.com/shared") == 1  # deduped across queries
    shared = next(s for s in result.sources if s["url"].endswith("/shared"))
    assert shared["published_at"] == "2026-01-15T00:00:00"
    assert shared["provider"] == "brave"
    assert "beta" in str(shared.get("also_queried_as"))


@pytest.mark.anyio
async def test_fetch_readable_404_is_completed_result_with_status():
    # Harness seam rule: a readable non-2xx response is a result carrying
    # its status code, not a transport failure.
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, headers={"content-type": "text/html"},
                              text="<html><body><p>Not here.</p></body></html>")

    result = await web_fetch_handler(
        _ctx(httpx.MockTransport(handler), _public_resolver({"example.com": PUBLIC_IP})),
        WebFetchArgs(url="https://example.com/missing"),
    )
    assert result.success is True
    assert result.metadata["status_code"] == 404
    assert "Not here." in result.content
    assert result.metadata["final_url"] == "https://example.com/missing"


@pytest.mark.anyio
async def test_fetch_cross_origin_redirect_is_refused():
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/start"):
            return httpx.Response(302, headers={"location": "https://other.example.org/final"})
        raise AssertionError("cross-origin hop must not be fetched")

    result = await web_fetch_handler(
        _ctx(httpx.MockTransport(handler), _public_resolver({"example.com": PUBLIC_IP})),
        WebFetchArgs(url="https://example.com/start"),
    )
    assert result.success is False
    assert result.metadata["error_type"] == "cross_origin_redirect"


@pytest.mark.anyio
async def test_fetch_json_content_type_and_unknown_charset():
    def json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "application/json"},
                              text='{"price": 42}')

    result = await web_fetch_handler(
        _ctx(httpx.MockTransport(json_handler), _public_resolver({"example.com": PUBLIC_IP})),
        WebFetchArgs(url="https://example.com/data.json"),
    )
    assert result.success is True
    assert '"price": 42' in result.content
    assert result.metadata["kind"] == "text"

    def charset_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=x-made-up-codec"},
            text="<html><body>hi</body></html>",
        )

    result = await web_fetch_handler(
        _ctx(httpx.MockTransport(charset_handler), _public_resolver({"example.com": PUBLIC_IP})),
        WebFetchArgs(url="https://example.com/x"),
    )
    assert result.success is False
    assert result.metadata["error_type"] == "unsupported_charset"


@pytest.mark.anyio
async def test_fetch_follows_public_redirect_and_rechecks():
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/start"):
            return httpx.Response(301, headers={"location": "/final"})
        return httpx.Response(200, headers={"content-type": "text/html"},
                              text="<html><body><p>Landed.</p></body></html>")

    resolver = _public_resolver({"example.com": PUBLIC_IP})
    result = await web_fetch_handler(
        _ctx(httpx.MockTransport(handler), resolver),
        WebFetchArgs(url="https://example.com/start"),
    )
    assert result.success is True
    assert "Landed." in result.content
    assert result.metadata["url"] == "https://example.com/final"
    assert result.metadata["redirects"] == 1
