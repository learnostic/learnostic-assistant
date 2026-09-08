import re

# Titan v2 handles ~8k tokens, but a *retrieval* chunk should be small and
# focused — a few hundred tokens — so the LLM gets a tight, relevant snippet
# instead of a whole page. ~2000 chars ≈ ~500 tokens.
DEFAULT_TARGET_CHARS = 2000
DEFAULT_OVERLAP_CHARS = 300

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> list[str]:
    # pypdf's line breaks land mid-sentence wherever the PDF wrapped a line,
    # not at paragraph boundaries — collapsing whitespace first and splitting
    # on sentence punctuation is a more reliable chunk boundary than "\n\n".
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    return _SENTENCE_SPLIT_RE.split(normalized)


def chunk_text(
    text: str,
    target_chars: int = DEFAULT_TARGET_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[str]:
    """Split text into overlapping, sentence-aligned chunks.

    Packs whole sentences into each chunk up to target_chars, then carries
    the tail sentences of the chunk just closed into the start of the next
    one (up to overlap_chars) so a chunk boundary never severs the context
    a retrieved chunk needs to make sense on its own.
    """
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
    """Chunk a whole document's extracted pages, prefixed with its title.

    Pages are joined before chunking (rather than chunked per-page) so a
    chunk can't get clipped right where a PDF happened to break a page —
    citations only need to point back to the document, not a page number.
    The title prefix gives every chunk's embedding standalone context, since
    a chunk is retrieved and read without the rest of the document around it.
    """
    full_text = "\n\n".join(page for page in pages if page.strip())
    return [f"{title}\n\n{chunk}" for chunk in chunk_text(full_text, target_chars, overlap_chars)]
