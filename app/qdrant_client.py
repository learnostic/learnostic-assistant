from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.http.models import Distance, KeywordIndexParams, KeywordIndexType, VectorParams

from app.config import settings

# Titan v2's default output size; embed_text doesn't override it.
TITAN_EMBED_DIMENSIONS = 1024

_client = QdrantClient(url=settings.qdrant_url)
# Ingestion stays sync (a background task); the agent's search is async.
_async_client = AsyncQdrantClient(url=settings.qdrant_url)


def get_qdrant_client() -> QdrantClient:
    return _client


def get_async_qdrant_client() -> AsyncQdrantClient:
    return _async_client


def ensure_collection() -> None:
    if _client.collection_exists(settings.qdrant_collection_name):
        return

    _client.create_collection(
        collection_name=settings.qdrant_collection_name,
        vectors_config=VectorParams(size=TITAN_EMBED_DIMENSIONS, distance=Distance.COSINE),
    )

    # is_tenant=True stores each tenant's points together, keeping search fast in one shared collection.
    _client.create_payload_index(
        collection_name=settings.qdrant_collection_name,
        field_name="tenant_id",
        field_schema=KeywordIndexParams(type=KeywordIndexType.KEYWORD, is_tenant=True),
    )
    _client.create_payload_index(
        collection_name=settings.qdrant_collection_name,
        field_name="doc_id",
        field_schema=KeywordIndexParams(type=KeywordIndexType.KEYWORD),
    )
