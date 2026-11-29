import asyncio
import uuid

from qdrant_client.http.models import FieldCondition, Filter, MatchAny, MatchValue, PointStruct

from app.chunker import chunk_document
from app.config import settings
from app.embeddings import embed_text
from app.qdrant_client import ensure_collection, get_async_qdrant_client, get_qdrant_client


def ingest_document(tenant_id: int, doc_id: str, title: str, pages: list[str]) -> int:
    """Chunk, embed and store one document; existing chunks for doc_id are replaced. Returns chunks written."""
    ensure_collection()

    chunks = chunk_document(pages, title=title)
    if not chunks:
        return 0

    # Embed before deleting, so a failed embedding keeps the document's old chunks searchable.
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=embed_text(chunk),
            payload={"tenant_id": str(tenant_id), "doc_id": doc_id, "chunk_index": index, "text": chunk},
        )
        for index, chunk in enumerate(chunks)
    ]
    delete_document(doc_id)
    get_qdrant_client().upsert(collection_name=settings.qdrant_collection_name, points=points)
    print(f"[knowledge-base ingest] doc_id={doc_id!r} tenant_id={tenant_id} stored {len(points)} chunk(s)", flush=True)

    return len(points)


def delete_document(doc_id: str) -> None:
    client = get_qdrant_client()
    if not client.collection_exists(settings.qdrant_collection_name):
        return
    client.delete(
        collection_name=settings.qdrant_collection_name,
        points_selector=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]),
    )


async def search_knowledge_base(tenant_id: int, question: str, doc_ids: list[str], k: int = 5) -> list[str]:
    """Top-k chunks for question, limited to this tenant AND the agent's linked documents. No docs, no results."""
    if not doc_ids:
        return []

    client = get_async_qdrant_client()
    if not await client.collection_exists(settings.qdrant_collection_name):
        return []

    # boto3 has no async API, so the embedding runs in a worker thread instead of blocking the event loop.
    vector = await asyncio.to_thread(embed_text, question)
    results = await client.query_points(
        collection_name=settings.qdrant_collection_name,
        query=vector,
        query_filter=knowledge_base_filter(tenant_id, doc_ids),
        limit=k,
    )
    return [point.payload["text"] for point in results.points]


def knowledge_base_filter(tenant_id: int, doc_ids: list[str]) -> Filter:
    return Filter(
        must=[
            FieldCondition(key="tenant_id", match=MatchValue(value=str(tenant_id))),
            FieldCondition(key="doc_id", match=MatchAny(any=list(doc_ids))),
        ]
    )
