import uuid

from qdrant_client.http.models import FieldCondition, Filter, MatchValue, PointStruct

from app.chunker import chunk_document
from app.config import settings
from app.embeddings import embed_text
from app.qdrant_client import get_qdrant_client


def ingest_document(tenant_id: int, doc_id: str, title: str, pages: list[str]) -> int:
    """Chunk, embed, and store one document's pages in Qdrant.

    Existing points for this doc_id are cleared first, so re-ingesting (a
    refresh after the source file changes) doesn't leave stale chunks from
    the previous version sitting alongside the new ones. Returns the number
    of chunks written.
    """
    delete_document(doc_id)

    chunks = chunk_document(pages, title=title)
    if not chunks:
        return 0

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=embed_text(chunk),
            payload={
                "tenant_id": str(tenant_id),
                "doc_id": doc_id,
                "chunk_index": index,
                "text": chunk,
            },
        )
        for index, chunk in enumerate(chunks)
    ]

    get_qdrant_client().upsert(collection_name=settings.qdrant_collection_name, points=points)

    print(
        f"[knowledge-base ingest] doc_id={doc_id!r} tenant_id={tenant_id} title={title!r} "
        f"stored {len(points)} chunk(s) in Qdrant collection {settings.qdrant_collection_name!r}",
        flush=True,
    )
    for point in points:
        print(
            f"[knowledge-base ingest]   chunk {point.payload['chunk_index']} "
            f"(point_id={point.id}, {len(point.payload['text'])} chars): {point.payload['text']!r}",
            flush=True,
        )

    return len(points)


def delete_document(doc_id: str) -> None:
    """Remove every chunk belonging to one document — used on delete and
    ahead of re-ingesting the same doc_id during a refresh."""
    get_qdrant_client().delete(
        collection_name=settings.qdrant_collection_name,
        points_selector=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]),
    )


def search_knowledge_base(tenant_id: int, question: str, k: int = 5) -> list[str]:
    """Returns the k chunks most relevant to question, from this tenant's
    knowledge base only (filtered on tenant_id — the collection is shared
    across tenants, see qdrant_client.ensure_collection's tenant-aware
    index). No relevance floor yet — always returns the top k regardless of
    how weak the match is; a score_threshold can be added later if that
    proves noisy. Returns [] if this tenant hasn't ingested anything yet, or
    nothing matches — callers decide how to handle an empty result."""
    results = get_qdrant_client().query_points(
        collection_name=settings.qdrant_collection_name,
        query=embed_text(question),
        query_filter=Filter(must=[FieldCondition(key="tenant_id", match=MatchValue(value=str(tenant_id)))]),
        limit=k,
    )
    return [point.payload["text"] for point in results.points]
