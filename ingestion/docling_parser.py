"""Granite Docling v2 2B ingestion pipeline with deterministic UUIDv5 chunk IDs and epoch invalidation."""

from __future__ import annotations

import hashlib
import io
import mimetypes
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from core.adapters import (
    AdapterSettings,
    EmbeddingProvider,
    SparseVector,
    build_embedding_provider,
)

_CORBEL_UUID_NS = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


@dataclass(frozen=True)
class DocumentChunk:
    point_id: str
    tenant_id: str
    doc_id: str
    chunk_index: int
    text: str
    page: int = 1
    section: str = ""
    filename: str = ""
    bbox: tuple[float, float, float, float] | None = None
    dense_vector: list[float] = field(default_factory=list)
    sparse_bm25: SparseVector | None = None


@runtime_checkable
class DoclingV2Parser(Protocol):
    """Parser protocol backed by Granite Docling v2 2B in production and deterministic splitter in dev."""

    def parse_and_chunk(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        filename: str,
        raw_bytes: bytes,
    ) -> list[DocumentChunk]: ...


def deterministic_chunk_id(tenant_id: str, doc_id: str, chunk_index: int, text: str) -> str:
    content_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return str(uuid.uuid5(_CORBEL_UUID_NS, f"{tenant_id}:{doc_id}:{chunk_index}:{content_sha}"))


class StubDoclingV2Parser:
    """Dev/test parser mirroring Docling v2 2B + HybridChunker provenance output."""

    def __init__(self, chunk_chars: int = 1200) -> None:
        self.chunk_chars = chunk_chars

    def _split_oversized(self, text: str) -> list[str]:
        if len(text) <= self.chunk_chars:
            return [text]
        parts: list[str] = []
        start = 0
        n = len(text)
        while start < n:
            end = min(start + self.chunk_chars, n)
            if end < n:
                ws = text.rfind(" ", start + self.chunk_chars // 2, end)
                if ws != -1:
                    end = ws
            piece = text[start:end].strip()
            if piece:
                parts.append(piece)
            start = end
        return parts

    def _extract_pages(self, filename: str, raw_bytes: bytes) -> list[tuple[int, str]]:
        is_pdf = filename.lower().endswith(".pdf") or raw_bytes.startswith(b"%PDF")
        if is_pdf:
            try:
                from pypdf import PdfReader

                reader = PdfReader(io.BytesIO(raw_bytes))
                pages: list[tuple[int, str]] = []
                for idx, page_obj in enumerate(reader.pages, start=1):
                    extracted = (page_obj.extract_text() or "").strip()
                    if extracted:
                        pages.append((idx, extracted))
                if pages:
                    return pages
            except Exception:
                pass
        text = raw_bytes.decode("utf-8", errors="replace").strip()
        return [(1, text)] if text else []

    def parse_and_chunk(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        filename: str,
        raw_bytes: bytes,
    ) -> list[DocumentChunk]:
        pages = self._extract_pages(filename, raw_bytes)
        if not pages:
            return []
        chunks: list[DocumentChunk] = []
        for page_num, page_text in pages:
            raw_paras = [p.strip() for p in page_text.split("\n\n") if p.strip()]
            paragraphs: list[str] = []
            for p in raw_paras:
                paragraphs.extend(self._split_oversized(p))
            buf = ""
            for para in paragraphs:
                if len(buf) + len(para) + 2 > self.chunk_chars and buf:
                    idx = len(chunks)
                    chunks.append(
                        DocumentChunk(
                            point_id=deterministic_chunk_id(tenant_id, doc_id, idx, buf),
                            tenant_id=tenant_id,
                            doc_id=doc_id,
                            chunk_index=idx,
                            text=buf,
                            page=page_num,
                            section=filename,
                            filename=filename,
                        )
                    )
                    buf = para
                else:
                    buf = f"{buf}\n\n{para}".strip() if buf else para
            if buf:
                idx = len(chunks)
                chunks.append(
                    DocumentChunk(
                        point_id=deterministic_chunk_id(tenant_id, doc_id, idx, buf),
                        tenant_id=tenant_id,
                        doc_id=doc_id,
                        chunk_index=idx,
                        text=buf,
                        page=page_num,
                        section=filename,
                        filename=filename,
                    )
                )
        return chunks


def _extract_bbox(raw_bbox: Any) -> tuple[float, float, float, float] | None:
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        return (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
    if isinstance(raw_bbox, dict):
        keys = ("l", "t", "r", "b")
        if all(k in raw_bbox for k in keys):
            return (
                float(raw_bbox["l"]),
                float(raw_bbox["t"]),
                float(raw_bbox["r"]),
                float(raw_bbox["b"]),
            )
    return None


class DoclingServeV2Parser:
    """Production parser calling Docling Serve (`ibm-granite/granite-docling-2b-v2`) + HybridChunker.

    Preserves tables, headings, page numbers, and bounding boxes while generating
    deterministic UUIDv5 point IDs `(tenant_id, doc_id, chunk_index, content_sha256)`.
    """

    _VLM_MODEL_ALIASES: dict[str, str] = {
        "ibm-granite/granite-docling-2b-v2": "granite_docling",
        "ibm-granite/granite-docling-258m": "granite_docling",
        "granite-docling": "granite_docling",
    }

    def __init__(
        self,
        *,
        serve_url: str = "http://localhost:5001",
        model_id: str = "ibm-granite/granite-docling-2b-v2",
        pipeline: str = "standard",
        timeout_seconds: float = 120.0,
        http_client: Any | None = None,
    ) -> None:
        self.serve_url = serve_url.rstrip("/")
        self.model_id = model_id
        self.pipeline = pipeline.strip().lower() or "standard"
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client

    def _parse_response_chunks(
        self,
        payload: dict[str, Any],
        *,
        tenant_id: str,
        doc_id: str,
        filename: str,
    ) -> list[DocumentChunk]:
        raw_items = payload.get("chunks")
        if raw_items is None and isinstance(payload.get("document"), dict):
            doc = payload["document"]
            raw_items = doc.get("chunks")
            if raw_items is None and doc.get("md_content"):
                raw_items = [{"text": doc["md_content"], "page_numbers": [1], "headings": [filename]}]
        if not raw_items:
            return []

        chunks: list[DocumentChunk] = []
        for idx, item in enumerate(raw_items):
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or item.get("content") or "").strip()
            if not text:
                continue

            headings = item.get("headings") or []
            if isinstance(headings, list) and headings:
                section = " > ".join(str(h).strip() for h in headings if str(h).strip())
            else:
                section = str(item.get("section") or filename)

            page = 1
            bbox: tuple[float, float, float, float] | None = None

            page_numbers = item.get("page_numbers")
            if isinstance(page_numbers, list) and page_numbers:
                page = int(page_numbers[0])
            elif item.get("page") is not None:
                page = int(item["page"])

            prov = item.get("prov") or (item.get("meta") or {}).get("prov")
            if isinstance(prov, list) and prov:
                first_prov = prov[0]
                if isinstance(first_prov, dict):
                    if first_prov.get("page_no") is not None:
                        page = int(first_prov["page_no"])
                    bbox = _extract_bbox(first_prov.get("bbox"))
            if bbox is None:
                bbox = _extract_bbox(item.get("bbox"))

            chunks.append(
                DocumentChunk(
                    point_id=deterministic_chunk_id(tenant_id, doc_id, idx, text),
                    tenant_id=tenant_id,
                    doc_id=doc_id,
                    chunk_index=idx,
                    text=text,
                    page=page,
                    section=section,
                    filename=filename,
                    bbox=bbox,
                )
            )
        return chunks

    def parse_and_chunk(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        filename: str,
        raw_bytes: bytes,
    ) -> list[DocumentChunk]:
        if not raw_bytes:
            return []
        import httpx

        endpoint = f"{self.serve_url}/v1/chunk/hybrid/file"
        data: dict[str, str] = {
            "convert_pipeline": self.pipeline,
            "convert_do_table_structure": "true",
            "chunking_use_markdown_tables": "true",
            "include_converted_doc": "false",
        }
        if self.pipeline == "vlm" and self.model_id:
            vlm_model = self._VLM_MODEL_ALIASES.get(self.model_id.strip().lower(), self.model_id.strip())
            data["convert_vlm_pipeline_model"] = vlm_model
        mime_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        files = {"files": (filename, raw_bytes, mime_type)}

        if self._http_client is not None:
            resp = self._http_client.post(endpoint, data=data, files=files, timeout=self.timeout_seconds)
            resp.raise_for_status()
            payload = resp.json()
        else:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(endpoint, data=data, files=files)
                resp.raise_for_status()
                payload = resp.json()

        return self._parse_response_chunks(
            payload,
            tenant_id=tenant_id,
            doc_id=doc_id,
            filename=filename,
        )


def build_docling_parser(settings: AdapterSettings) -> DoclingV2Parser:
    """Factory returning DoclingServeV2Parser in production mode and StubDoclingV2Parser in dummy/local mode."""
    import os

    url = settings.docling_serve_url.strip()
    if settings.mode == "production" and url.lower() not in {"", "local", "stub"}:
        timeout = float(os.getenv("CORBEL_DOCLING_TIMEOUT_SECONDS", "600"))
        pipeline = os.getenv("CORBEL_DOCLING_PIPELINE", "standard")
        return DoclingServeV2Parser(
            serve_url=url,
            model_id=settings.docling_model,
            pipeline=pipeline,
            timeout_seconds=timeout,
        )
    return StubDoclingV2Parser()


class IngestionPipeline:
    """Coordinates Docling v2 2B chunking, dense+BM25 embedding, index upsert, and corpus_epoch bump."""

    def __init__(
        self,
        *,
        rag_engine: Any,
        parser: DoclingV2Parser | None = None,
        embedder: EmbeddingProvider | None = None,
        settings: AdapterSettings | None = None,
    ) -> None:
        self.settings = settings or AdapterSettings.from_env()
        self.parser = parser or build_docling_parser(self.settings)
        self.embedder = embedder or build_embedding_provider(self.settings)
        self.rag_engine = rag_engine

    def ingest_bytes(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        filename: str,
        raw_bytes: bytes,
    ) -> dict[str, Any]:
        raw_chunks = self.parser.parse_and_chunk(
            tenant_id=tenant_id,
            doc_id=doc_id,
            filename=filename,
            raw_bytes=raw_bytes,
        )
        if not raw_chunks:
            return {"tenant_id": tenant_id, "doc_id": doc_id, "chunks_indexed": 0}

        batch_size = 64
        total_indexed = 0
        new_epoch = 0
        for start in range(0, len(raw_chunks), batch_size):
            batch = raw_chunks[start : start + batch_size]
            texts = [c.text for c in batch]
            dense_vecs = self.embedder.embed_dense(texts)
            sparse_vecs = self.embedder.embed_sparse_bm25(texts)

            enriched: list[DocumentChunk] = []
            for chunk, d_vec, s_vec in zip(batch, dense_vecs, sparse_vecs):
                enriched.append(
                    DocumentChunk(
                        point_id=chunk.point_id,
                        tenant_id=chunk.tenant_id,
                        doc_id=chunk.doc_id,
                        chunk_index=chunk.chunk_index,
                        text=chunk.text,
                        page=chunk.page,
                        section=chunk.section,
                        filename=chunk.filename or filename,
                        bbox=chunk.bbox,
                        dense_vector=d_vec,
                        sparse_bm25=s_vec,
                    )
                )

            new_epoch = self.rag_engine.upsert_chunks(tenant_id=tenant_id, chunks=enriched)
            total_indexed += len(enriched)

        return {
            "tenant_id": tenant_id,
            "doc_id": doc_id,
            "parser": self.settings.docling_model,
            "chunks_indexed": total_indexed,
            "corpus_epoch": new_epoch,
        }

    def delete_document(self, *, tenant_id: str, doc_id: str) -> dict[str, Any]:
        """Delete all chunks for a document and atomically increment the tenant corpus_epoch."""
        new_epoch = self.rag_engine.delete_document(tenant_id=tenant_id, doc_id=doc_id)
        return {
            "tenant_id": tenant_id,
            "doc_id": doc_id,
            "deleted": True,
            "corpus_epoch": new_epoch,
        }
