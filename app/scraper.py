import ipaddress
import re
import socket
from urllib.parse import urljoin, urlparse

import httpx

_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")

_MAX_BYTES = 5 * 1024 * 1024
_MAX_REDIRECTS = 5
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; LearnosticKnowledgeBase/1.0)"}


class BlockedUrlError(ValueError):
    """The link points somewhere the scraper must not fetch."""


def _check_url(url: str) -> None:
    """Allows only http(s) URLs whose host resolves to public addresses, never our own network."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise BlockedUrlError("Only http and https links can be added")

    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(parsed.hostname, None)}
    except socket.gaierror as exc:
        raise BlockedUrlError(f"Could not resolve {parsed.hostname}") from exc

    for address in addresses:
        if not ipaddress.ip_address(address.split("%")[0]).is_global:
            raise BlockedUrlError("Links to private or internal addresses are not allowed")


def _read_capped(response: httpx.Response) -> str:
    body = bytearray()
    for part in response.iter_bytes():
        body.extend(part)
        if len(body) > _MAX_BYTES:
            raise BlockedUrlError("The page is larger than 5 MB")
    return body.decode(response.encoding or "utf-8", errors="replace")


def fetch_link_text(url: str) -> str:
    """Readable text of a public web page: tags, scripts and styles stripped (menus and footers stay in)."""
    with httpx.Client(timeout=15.0, headers=_HEADERS, follow_redirects=False) as client:
        for _ in range(_MAX_REDIRECTS + 1):
            _check_url(url)
            with client.stream("GET", url) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["location"])
                    continue
                response.raise_for_status()
                html = _read_capped(response)
                break
        else:
            raise BlockedUrlError("The link redirects too many times")

    html = _SCRIPT_STYLE_RE.sub(" ", html)
    text = _TAG_RE.sub(" ", html)
    return re.sub(r"\s+", " ", text).strip()
