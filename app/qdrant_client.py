from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, KeywordIndexParams, KeywordIndexType, VectorParams

from app.config import settings

# Matches Titan v2's default output size (embed_text in embeddings.py doesn't
# pass a "dimensions" override, so it returns the model's default).
TITAN_EMBED_DIMENSIONS = 1024

_client = QdrantClient(url=settings.qdrant_url)


def get_qdrant_client() -> QdrantClient:
    return _client


def ensure_collection() -> None:
    if _client.collection_exists(settings.qdrant_collection_name):
        return

    _client.create_collection(
        collection_name=settings.qdrant_collection_name,
        vectors_config=VectorParams(size=TITAN_EMBED_DIMENSIONS, distance=Distance.COSINE),
    )

    # is_tenant=True tells Qdrant every query filters on this field, so it
    # physically co-locates each tenant's points instead of scattering them —
    # search stays fast without needing a separate collection per tenant.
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
