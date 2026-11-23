import io

import boto3
from pypdf import PdfReader

from app.config import settings
from app.ingestion import delete_document, ingest_document
from app.mpa_client import update_knowledge_base_status
from app.scraper import fetch_link_text

_s3 = boto3.client("s3", region_name=settings.aws_region)


def _fetch_pdf_pages(s3_path: str) -> list[str]:
    response = _s3.get_object(Bucket=settings.mpa_customer_bucket, Key=s3_path)
    pdf_bytes = response["Body"].read()
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return [page.extract_text() or "" for page in reader.pages]


def process_resource(
    doc_id: str,
    tenant_id: int,
    tenant_name: str,
    resource_type: str,
    title: str,
    source_url: str | None,
    s3_path: str | None,
) -> None:
    """Runs the full chunk -> embed -> store pipeline for one uploaded PDF
    or link, then reports the result back to mpa-app. Runs as a FastAPI
    background task — the /knowledge-base/ingest route has already
    responded to Laravel by the time this executes, so any failure here is
    only ever surfaced through the status callback, never an HTTP response.
    """
    try:
        if resource_type == "pdf":
            pages = _fetch_pdf_pages(s3_path)
        else:
            pages = [fetch_link_text(source_url)]

        chunks_written = ingest_document(tenant_id, doc_id, title, pages)

        if chunks_written == 0:
            update_knowledge_base_status(tenant_name, doc_id, "failed", "No extractable text was found")
            return

        update_knowledge_base_status(tenant_name, doc_id, "ready")
    except Exception as exc:
        update_knowledge_base_status(tenant_name, doc_id, "failed", str(exc))


def process_deletion(doc_id: str) -> None:
    delete_document(doc_id)
