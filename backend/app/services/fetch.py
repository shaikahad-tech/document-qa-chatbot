"""Download one public web page, PDF or text file for ``POST /api/documents/url``.

The URL comes from the client and is opened by the server, so it could point at
the server's own network. Every hop is checked: http(s) on its default port, no
credentials, and a host whose addresses are *all* on the public internet. The
connection then goes to the very address that was checked, so a second DNS
answer cannot redirect it, while TLS still verifies the real host name.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
import socket
import zlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import unquote

import httpx

from .ingest import IngestionError

logger = logging.getLogger(__name__)

__all__ = ["FetchError", "FetchedFile", "fetch_url"]

MAX_REDIRECTS = 3
#: The whole import, DNS and redirects included.
TIME_LIMIT_SECONDS = 20.0
#: Short to connect, so a dead IPv6 route leaves time for the IPv4 address.
TIMEOUT = httpx.Timeout(10.0, connect=3.0)
HEADERS = {
    "User-Agent": "document-qa/1.0",
    "Accept": "text/html, application/xhtml+xml, application/pdf, text/plain, text/markdown",
    "Accept-Encoding": "identity",
}
_EXTENSIONS = {
    "text/html": ".html",
    "application/xhtml+xml": ".html",
    "application/pdf": ".pdf",
    "text/plain": ".txt",
    "text/markdown": ".md",
}
_META_CHARSET_RE = re.compile(rb"<meta[^>]+charset\s*=\s*[\"']?\s*([\w.:-]+)", re.IGNORECASE)
#: Obsolete "::127.0.0.1" notation; no public host uses it.
_IPV4_COMPATIBLE = ipaddress.ip_network("::/96")
_NAT64 = ipaddress.ip_network("64:ff9b::/96")


class FetchError(IngestionError):
    """The page could not be imported. The message is client-safe."""


@dataclass(frozen=True)
class FetchedFile:
    data: bytes
    filename: str
    mime: str


async def _resolve(host: str, port: int) -> list[str]:
    loop = asyncio.get_running_loop()
    found = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(str(entry[4][0]) for entry in found))


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address):
        if ip in _IPV4_COMPATIBLE:
            return False
        # IPv6 forms that lead to an IPv4 host are judged by that host.
        inner = ip.ipv4_mapped or ip.sixtofour
        if ip in _NAT64:
            inner = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        ip = inner or ip
    return ip.is_global and not ip.is_multicast


async def _public_addresses(
    url: httpx.URL, resolve: Callable[[str, int], Awaitable[list[str]]]
) -> list[str]:
    """The addresses ``url`` may be fetched from, or a :class:`FetchError`."""
    if url.scheme not in ("http", "https") or not url.host:
        raise FetchError("Enter a full web address that starts with http:// or https://.")
    if url.userinfo:
        raise FetchError("Web addresses that contain a user name or password are not accepted.")
    if url.port is not None:  # httpx reports a default port as None
        raise FetchError("Web addresses with a port number are not accepted.")
    try:
        addresses = await resolve(
            url.raw_host.decode("ascii"), 443 if url.scheme == "https" else 80
        )
    except (OSError, UnicodeError) as exc:
        raise FetchError("That web site could not be found. Check the address.") from exc
    if not addresses or not all(map(_is_public, addresses)):
        raise FetchError("That address is not on the public internet, so it cannot be imported.")
    return addresses


async def _get(
    client: httpx.AsyncClient, url: httpx.URL, addresses: list[str], max_bytes: int
) -> tuple[httpx.Response, bytes]:
    """Fetch ``url`` from one of the checked ``addresses``; the body is capped."""
    for position, address in enumerate(addresses):
        request = client.build_request(
            "GET",
            url.copy_with(host=address),
            headers={"Host": url.netloc.decode("ascii")},
            extensions={"sni_hostname": url.raw_host.decode("ascii")},
        )
        try:
            response = await client.send(request, stream=True)
            break
        except (httpx.ConnectError, httpx.ConnectTimeout):
            if position == len(addresses) - 1:
                raise
    try:
        if response.status_code != 200:
            return response, b""
        body = bytearray()
        async for chunk in response.aiter_raw():
            body += chunk
            if len(body) > max_bytes:
                raise _too_large(max_bytes)
        return response, bytes(body)
    finally:
        await response.aclose()


def _too_large(max_bytes: int) -> FetchError:
    return FetchError(f"That page is too large. The limit is {max_bytes // (1024 * 1024)} MB.")


def _decompressed(data: bytes, encoding: str, max_bytes: int) -> bytes:
    """Undo gzip from a server that ignored ``Accept-Encoding``, within the cap."""
    if encoding in ("", "identity"):
        return data
    if encoding not in ("gzip", "x-gzip"):
        raise FetchError("That site sent the page in a compressed form that cannot be read.")
    try:
        plain = zlib.decompressobj(wbits=31).decompress(data, max_bytes + 1)
    except zlib.error as exc:
        raise FetchError("That site sent a damaged page.") from exc
    if len(plain) > max_bytes:
        raise _too_large(max_bytes)
    return plain


def _as_utf8(data: bytes, response: httpx.Response) -> bytes:
    """Text in the encoding the loaders expect; the page or its header names the original."""
    declared = _META_CHARSET_RE.search(data[:4096])
    charset = response.charset_encoding or (declared.group(1).decode("ascii") if declared else "")
    if not charset or charset.lower() in ("utf-8", "utf8"):
        return data
    try:
        return data.decode(charset, errors="replace").encode("utf-8", errors="replace")
    except (LookupError, ValueError):
        return data


def _filename(url: httpx.URL, extension: str) -> str:
    stem = PurePosixPath(unquote(url.path)).stem or url.host
    return re.sub(r"[\x00-\x1f\\/]+", " ", stem)[:100] + extension


async def fetch_url(
    address: str,
    max_bytes: int,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    resolve: Callable[[str, int], Awaitable[list[str]]] = _resolve,
) -> FetchedFile:
    """Download ``address``, following at most ``MAX_REDIRECTS`` checked redirects."""
    try:
        async with (
            asyncio.timeout(TIME_LIMIT_SECONDS),
            # trust_env=False: a proxy would do its own, unchecked, DNS lookup.
            httpx.AsyncClient(
                transport=transport,
                trust_env=False,
                follow_redirects=False,
                headers=HEADERS,
                timeout=TIMEOUT,
            ) as client,
        ):
            url = httpx.URL(address.strip())
            for _ in range(MAX_REDIRECTS + 1):
                addresses = await _public_addresses(url, resolve)
                response, data = await _get(client, url, addresses, max_bytes)
                if not response.has_redirect_location:
                    break
                url = url.join(response.headers["location"])
            else:
                raise FetchError("That address redirects too many times.")
    except TimeoutError as exc:
        raise FetchError("That site took too long to answer.") from exc
    except httpx.InvalidURL as exc:
        raise FetchError("That is not a valid web address.") from exc
    except httpx.HTTPError as exc:
        logger.info("url import failed: %s: %s", type(exc).__name__, exc)
        raise FetchError("That site could not be reached.") from exc

    if response.status_code != 200:
        raise FetchError(f"That site answered with an error ({response.status_code}).")
    mime = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    extension = _EXTENSIONS.get(mime)
    if extension is None:
        raise FetchError("Only web pages, PDF files and plain text can be imported.")
    data = _decompressed(
        data, response.headers.get("content-encoding", "").strip().lower(), max_bytes
    )
    if extension != ".pdf":
        data = _as_utf8(data, response)
    return FetchedFile(data=data, filename=_filename(url, extension), mime=mime)
