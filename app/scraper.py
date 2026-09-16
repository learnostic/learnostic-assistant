import re

import httpx

_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")


def fetch_link_text(url: str) -> str:
    """Fetch a URL and return its readable text.

    This is a basic first version — strips <script>/<style> and all HTML
    tags, but doesn't attempt real content extraction (nav/ads/footers stay
    mixed in with the article body). Good enough to make links searchable
    now; a proper readability-style extractor is a later improvement, not a
    blocker for this pipeline working end to end.
    """
    response = httpx.get(
        url,
        timeout=15.0,
        follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0 (compatible; LearnosticKnowledgeBase/1.0)"},
    )
    response.raise_for_status()

    html = _SCRIPT_STYLE_RE.sub(" ", response.text)
    text = _TAG_RE.sub(" ", html)
    return re.sub(r"\s+", " ", text).strip()
