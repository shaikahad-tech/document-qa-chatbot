"""URL import: what the server may connect to, and what it accepts back."""

from __future__ import annotations

import asyncio
import gzip

import app.services.fetch as fetch
import httpx
import pytest
from app.services.fetch import FetchError, fetch_url

PUBLIC = "93.184.215.14"
HTML = {"content-type": "text/html"}


def page(body: bytes, status: int = 200, **headers: str) -> httpx.Response:
    """A response whose body is still on the wire, as a real transport returns it."""
    headers = {name.replace("_", "-"): value for name, value in headers.items()}
    return httpx.Response(status, headers=HTML | headers, stream=httpx.ByteStream(body))


def run(url: str, handler=None, dns=None, max_bytes: int = 1024 * 1024):
    """Fetch ``url`` with a stub network; returns ``(result, requests sent)``."""
    sent: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return handler(request) if handler else page(b"hi")

    async def resolve(host: str, _port: int) -> list[str]:
        return (dns or {}).get(host, [PUBLIC])

    result = asyncio.run(
        fetch_url(url, max_bytes, transport=httpx.MockTransport(respond), resolve=resolve)
    )
    return result, sent


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.0.0.5",
        "172.16.3.4",
        "192.168.1.1",
        "100.64.0.1",
        "169.254.169.254",
        "0.0.0.0",
        "224.0.0.1",
        "::1",
        "::",
        "fe80::1",
        "fd00::1",
        "ff02::1",
        "::127.0.0.1",
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
        "2002:7f00:1::",
        "64:ff9b::a9fe:a9fe",
    ],
)
def test_a_host_on_a_private_network_is_never_contacted(address: str) -> None:
    def must_not_connect(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("connected")

    for answers in ([address], [PUBLIC, address]):  # one bad answer spoils the host
        with pytest.raises(FetchError, match="public internet"):
            run("https://evil.example/", must_not_connect, {"evil.example": answers})


def test_literal_addresses_are_refused_with_the_real_resolver() -> None:
    for host in ("127.0.0.1", "2130706433", "0x7f.1", "[::1]", "[::ffff:127.0.0.1]", "localhost"):
        with pytest.raises(FetchError, match=r"public internet|could not be found"):
            asyncio.run(fetch_url(f"http://{host}/", 1000))


@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.com/a",
        "file:///etc/passwd",
        "example.com",
        "http://example.com:8000/",
        "http://example.com:443/",
        "http://user:pw@example.com/",
        "http://",
        "http://[::1/",
        "",
    ],
)
def test_other_kinds_of_address_are_refused(url: str) -> None:
    with pytest.raises(FetchError):
        run(url)


def test_the_connection_goes_to_the_checked_address_under_the_real_name() -> None:
    _, sent = run("https://example.com/a?b=c", dns={"example.com": ["2606:2800:21f::1"]})

    assert str(sent[0].url) == "https://[2606:2800:21f::1]/a?b=c"
    assert sent[0].headers["host"] == "example.com"
    assert sent[0].extensions["sni_hostname"] == "example.com"


def test_every_redirect_is_checked_again() -> None:
    def to(location: str):
        return lambda _request: httpx.Response(302, headers={"location": location})

    for location in ("http://169.254.169.254/latest", "//inside.example/", "http://a.example:22/"):
        with pytest.raises(FetchError, match=r"public internet|port number"):
            run("https://a.example/", to(location), {"inside.example": ["10.0.0.1"]} | {
                "169.254.169.254": ["169.254.169.254"]
            })
    with pytest.raises(FetchError, match="too many"):
        run("https://a.example/", to("/again"))


def test_a_short_redirect_chain_is_followed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/old":
            return httpx.Response(301, headers={"location": "/new/Pump%20guide.html"})
        return page(b"<p>pumps</p>")

    result, sent = run("https://a.example/old", handler)

    assert (result.data, result.filename) == (b"<p>pumps</p>", "Pump guide.html")
    assert len(sent) == 2


def test_an_oversized_body_is_refused_compressed_or_not() -> None:
    big = b"a" * 5000
    for response in (page(big), page(gzip.compress(big), content_encoding="gzip")):
        with pytest.raises(FetchError, match="too large"):
            run("https://a.example/", lambda _r, answer=response: answer, max_bytes=1000)


def test_only_successful_pages_pdfs_and_text_are_accepted() -> None:
    with pytest.raises(FetchError, match="Only web pages"):
        run("https://a.example/", lambda _r: page(b"x", content_type="image/png"))
    with pytest.raises(FetchError, match="404"):
        run("https://a.example/", lambda _r: page(b"", 404))


def test_a_slow_site_is_given_up_on(monkeypatch) -> None:
    monkeypatch.setattr(fetch, "TIME_LIMIT_SECONDS", 0.05)

    async def never(_host: str, _port: int) -> list[str]:
        await asyncio.sleep(30)
        return []

    with pytest.raises(FetchError, match="too long"):
        asyncio.run(fetch_url("https://a.example/", 1000, resolve=never))


def test_a_legacy_charset_is_converted() -> None:
    body = '<meta charset="windows-1252"><p>café</p>'.encode("cp1252")
    result, _ = run("https://a.example/", lambda _r: page(body))
    assert "café" in result.data.decode("utf-8")


def test_a_dead_ipv6_route_falls_back_to_ipv4() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if ":" in request.url.host:
            raise httpx.ConnectTimeout("no route")
        return page(b"hi")

    result, sent = run("https://a.example/", handler, {"a.example": ["2606:2800:21f::1", PUBLIC]})

    assert (result.data, len(sent)) == (b"hi", 2)
    assert sent[0].extensions["timeout"]["connect"] * 2 < fetch.TIME_LIMIT_SECONDS
