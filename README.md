# Learnostic Assistant

AI-powered Q&A assistant for Learnostic staff. Ask questions about students in
plain English and get instant, read-only answers pulled from the database —
powered by Claude and text-to-SQL.

## What it does (current scope)

- Staff type a natural-language question about student data (e.g. "which
  students haven't logged in for 2 weeks?").
- Claude translates the question into a **read-only** SQL query against the
  Learnostic database.
- The query runs, and the result is turned back into a plain-English answer.
- No write access, no side effects — this is a query/insight tool only.

## Knowledge Base

Staff upload PDFs or add links in the CRM; agents answer from the documents
linked to them.

### Ingestion

1. mpa-app creates a `knowledge_base_resources` row (`doc_id` is a UUID) and
   calls `POST /knowledge-base/ingest` (`x-internal-api-key`). The route
   returns `202` and the work runs as a background task
   (`app/knowledge_base_pipeline.py::process_resource`).
2. **Extract text.** A PDF is read from the customer S3 bucket with pypdf.
   A link is fetched by `app/scraper.py`, which only fetches public http(s)
   addresses (private/internal IPs are blocked on every redirect), caps
   pages at 5 MB and strips tags, scripts and styles.
3. **Chunk** (`app/chunker.py`): sentence-aligned chunks of ~2000 chars
   with ~300 chars overlap, each prefixed with the document title.
4. **Embed and store** (`app/ingestion.py::ingest_document`): every chunk
   is embedded with Titan first; only then are the document's old chunks
   deleted and the new ones saved, so a failed re-ingest keeps the old
   version searchable.
5. **Report back**: `PATCH /t/{tenant}/internal/knowledge-base/{doc_id}/status`
   with `ready` or `failed` (+ `error_message`), retried up to 3 times. This
   is the only way a failure reaches the CRM.

`DELETE /knowledge-base/{doc_id}` removes all of a document's chunks.

### Storage (Qdrant)

One shared collection (`QDRANT_COLLECTION_NAME`), 1024-dim cosine vectors,
created on first ingest. Each chunk is one point with payload
`{tenant_id, doc_id, chunk_index, text}`. `tenant_id` is a tenant index
(each school's points are stored together); `doc_id` is a keyword index.

### Search

`search_knowledge_base(tenant_id, question, doc_ids, k=5)` returns the top
chunks filtered to the tenant **and** the agent's linked `doc_ids`. An agent
with no linked documents gets no results.

### Known limitation

Link scraping is tag-stripping only, so menus and footers stay mixed in with
the page content.

## Future direction

This repo is the foundation for Learnostic's broader internal AI system:
agents that turn student data into insight and action — expanding from
natural-language Q&A into things like renewal-risk scoring and other staff
workflows. The text-to-SQL assistant is the first building block; later
phases will layer additional agents on top of the same data access and
reasoning core.

## Status

Early setup — scaffolding only, no implementation yet.

## Tech stack

- Claude (Anthropic API) for natural language → SQL translation and
  answer generation
- Read-only connection to the Learnostic database
- (Backend/frontend framework TBD)

## Getting started

TBD — project scaffolding in progress.
