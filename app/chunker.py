import re

# ~2000 chars ≈ 500 tokens: small, focused retrieval snippets rather than whole pages.
DEFAULT_TARGET_CHARS = 2000
DEFAULT_OVERLAP_CHARS = 300

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> list[str]:
    # PDF line breaks land mid-sentence, so split on sentence punctuation instead.
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    return _SENTENCE_SPLIT_RE.split(normalized)


def chunk_text(
    text: str,
    target_chars: int = DEFAULT_TARGET_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[str]:
    """Sentence-aligned chunks; each starts with the previous chunk's last sentences (up to overlap_chars)."""
    sentences = _split_sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        sentence_len = len(sentence) + 1

        if current and current_len + sentence_len > target_chars:
            chunks.append(" ".join(current))

            overlap: list[str] = []
            overlap_len = 0
            for s in reversed(current):
                if overlap_len + len(s) > overlap_chars:
                    break
                overlap.insert(0, s)
                overlap_len += len(s) + 1
            current, current_len = overlap, overlap_len

        current.append(sentence)
        current_len += sentence_len

    if current:
        chunks.append(" ".join(current))

    return chunks


def chunk_document(
    pages: list[str],
    title: str,
    target_chars: int = DEFAULT_TARGET_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[str]:
    """Chunks the whole document (pages joined) and prefixes each chunk with the title for standalone context."""
    full_text = "\n\n".join(page for page in pages if page.strip())
    return [f"{title}\n\n{chunk}" for chunk in chunk_text(full_text, target_chars, overlap_chars)]
