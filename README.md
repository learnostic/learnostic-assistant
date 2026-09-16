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

## Knowledge Base Ingestion

Staff can add external content to a tenant's knowledge base so the sales
agent can ground its answers in it. This section documents the **link**
path end to end — the PDF path shares the same chunk/embed/store step, it
just starts from an S3-uploaded file instead of a scraped URL.

### End-to-end flow

1. A staff member submits a URL + title from the mpa-app dashboard
   (`POST /t/{tenant}/knowledge-base` → `KnowledgeBaseController::store()`
   in mpa-app). mpa-app creates a `knowledge_base_resources` row
   (`status: pending`, `doc_id` a fresh UUID) and calls this service.
2. `POST /knowledge-base/ingest` (`app/main.py`, protected by
   `x-internal-api-key`) accepts the job and returns `202` immediately —
   the actual work runs as a FastAPI background task
   (`process_resource()` in `app/knowledge_base_pipeline.py`), since
   mpa-app's trigger call isn't willing to wait for it.
3. **Scrape** (`app/scraper.py::fetch_link_text()`) — fetches the URL over
   HTTP, strips `<script>`/`<style>` blocks and all remaining HTML tags,
   and collapses whitespace down to plain text. This is a basic first
   version: no readability-style content extraction, so nav/ads/footer
   text stays mixed in with the article body.
4. **Chunk** (`app/chunker.py::chunk_document()`) — joins the page(s) of
   text, splits it into overlapping, sentence-aligned chunks (~2000 chars
   target, ~300 chars overlap — small enough for a focused retrieval
   snippet, sentence-aligned so a chunk is never cut off mid-thought), and
   prefixes every chunk with the resource's title so each chunk's
   embedding carries standalone context (a chunk is retrieved and read
   without the rest of the document around it).
5. **Embed + store** (`app/ingestion.py::ingest_document()`) — embeds each
   chunk (`app/embeddings.py::embed_text()`) and upserts it into Qdrant as
   a point with payload `{tenant_id, doc_id, chunk_index, text}`. Any
   existing points for this `doc_id` are deleted first, so re-ingesting
   the same resource (e.g. after editing the source) doesn't leave stale
   chunks sitting alongside the new ones.
6. **Report status back** — on success,
   `update_knowledge_base_status(tenant_name, doc_id, "ready")` calls
   mpa-app's `PATCH /internal/knowledge-base/{docId}/status`
   (`KnowledgeBaseController::updateStatus()`), which flips the
   resource's `status` column. On failure (network error, or 0
   extractable chunks), it's marked `failed` with an `error_message`
   instead — this callback is the *only* way a failure surfaces, since
   the background task runs after mpa-app has already gotten its `202`.
7. Staff see the `pending → ready`/`failed` transition in the dashboard
   via `GET /t/{tenant}/knowledge-base`.

### What actually gets stored

Every chunk becomes one Qdrant point:

| Field | Meaning |
|---|---|
| `id` | a fresh UUID, unrelated to `doc_id` |
| `vector` | the chunk's embedding |
| `payload.tenant_id` | which tenant this chunk belongs to (as a string) |
| `payload.doc_id` | the `KnowledgeBaseResource.doc_id` this chunk came from |
| `payload.chunk_index` | the chunk's position within the document, 0-based |
| `payload.text` | the actual chunk text (title-prefixed), verbatim |

`ingest_document()` prints a summary line plus one preview line per chunk
(tagged `[knowledge-base ingest]`) right after the Qdrant upsert, so you
can confirm exactly what landed in the DB by tailing the container logs.

### Known limitation

The scraper does no real content extraction — it's tag-stripping only. A
proper readability-style extractor (isolating the article body from
nav/ads/footers) is a planned improvement, not built yet.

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
