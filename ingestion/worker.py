"""Async 1M-document ingestion queue, S3/MinIO raw object store, and Redis Streams worker.

Supports:
- Raw document archival at `s3://{bucket}/{tenant_id}/{doc_id}/{filename}` (S3/MinIO in production,
  in-memory store in dummy/test mode).
- Redis Streams (`corbel:ingest:stream`) consumer group worker (`XADD` / `XREADGROUP` / `XACK`)
  so `POST /documents/ingest` can return `202 Accepted` in async/production mode.
- Deterministic UUIDv5 chunking via `IngestionPipeline` and atomic tenant `corpus_epoch` bumps
  on both ingest and delete jobs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable

from core.adapters import AdapterSettings

logger = logging.getLogger("corbel.ingestion.worker")

DEFAULT_INGEST_STREAM = "corbel:ingest:stream"
DEFAULT_CONSUMER_GROUP = "corbel-ingest-workers"


def build_s3_key(tenant_id: str, doc_id: str, filename: str) -> str:
    clean_name = os.path.basename(filename or "document.txt")
    return f"{tenant_id}/{doc_id}/{clean_name}"


def build_s3_uri(bucket: str, tenant_id: str, doc_id: str, filename: str) -> str:
    return f"s3://{bucket}/{build_s3_key(tenant_id, doc_id, filename)}"


def parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    if not s3_uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI: {s3_uri!r}")
    rest = s3_uri[len("s3://") :]
    if "/" not in rest:
        raise ValueError(f"S3 URI missing object key: {s3_uri!r}")
    bucket, key = rest.split("/", 1)
    return bucket, key


@dataclass(frozen=True)
class IngestionJob:
    job_id: str
    tenant_id: str
    doc_id: str
    filename: str
    s3_uri: str
    content_sha256: str
    enqueued_at: str
    action: str = "ingest"  # "ingest" | "delete"
    stream_message_id: str = ""

    def to_fields(self) -> dict[str, str]:
        data = asdict(self)
        data.pop("stream_message_id", None)
        return {k: str(v) for k, v in data.items()}

    @classmethod
    def from_fields(cls, fields: dict[Any, Any], *, stream_message_id: str = "") -> "IngestionJob":
        norm: dict[str, str] = {}
        for k, v in fields.items():
            ks = k.decode("utf-8") if isinstance(k, bytes) else str(k)
            vs = v.decode("utf-8") if isinstance(v, bytes) else str(v)
            norm[ks] = vs
        return cls(
            job_id=norm["job_id"],
            tenant_id=norm["tenant_id"],
            doc_id=norm["doc_id"],
            filename=norm.get("filename", "document.txt"),
            s3_uri=norm.get("s3_uri", ""),
            content_sha256=norm.get("content_sha256", ""),
            enqueued_at=norm.get("enqueued_at", ""),
            action=norm.get("action", "ingest"),
            stream_message_id=stream_message_id,
        )


@runtime_checkable
class RawObjectStore(Protocol):
    def put_object(self, *, tenant_id: str, doc_id: str, filename: str, raw_bytes: bytes) -> str: ...
    def get_object(self, s3_uri: str) -> bytes: ...
    def delete_object(self, s3_uri: str) -> None: ...


class InMemoryObjectStore:
    """Deterministic in-memory object store matching S3 URI layout for local dev and tests."""

    def __init__(self, bucket: str = "corbel-docs") -> None:
        self.bucket = bucket
        self._objects: dict[str, bytes] = {}

    def put_object(self, *, tenant_id: str, doc_id: str, filename: str, raw_bytes: bytes) -> str:
        uri = build_s3_uri(self.bucket, tenant_id, doc_id, filename)
        self._objects[uri] = bytes(raw_bytes)
        return uri

    def get_object(self, s3_uri: str) -> bytes:
        if s3_uri not in self._objects:
            raise FileNotFoundError(f"Object not found: {s3_uri}")
        return self._objects[s3_uri]

    def delete_object(self, s3_uri: str) -> None:
        self._objects.pop(s3_uri, None)


class S3ObjectStore:
    """Production S3/MinIO raw object store using lazy `boto3` import."""

    def __init__(
        self,
        *,
        bucket: str = "corbel-docs",
        endpoint_url: str = "",
        client: Any | None = None,
    ) -> None:
        self.bucket = bucket
        self.endpoint_url = endpoint_url
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            import boto3

            kwargs: dict[str, Any] = {}
            if self.endpoint_url:
                kwargs["endpoint_url"] = self.endpoint_url
            self._client = boto3.client("s3", **kwargs)
        return self._client

    def put_object(self, *, tenant_id: str, doc_id: str, filename: str, raw_bytes: bytes) -> str:
        key = build_s3_key(tenant_id, doc_id, filename)
        self._get_client().put_object(Bucket=self.bucket, Key=key, Body=raw_bytes)
        return f"s3://{self.bucket}/{key}"

    def get_object(self, s3_uri: str) -> bytes:
        bucket, key = parse_s3_uri(s3_uri)
        resp = self._get_client().get_object(Bucket=bucket, Key=key)
        body = resp["Body"]
        return body.read() if hasattr(body, "read") else bytes(body)

    def delete_object(self, s3_uri: str) -> None:
        bucket, key = parse_s3_uri(s3_uri)
        self._get_client().delete_object(Bucket=bucket, Key=key)


@runtime_checkable
class IngestionQueue(Protocol):
    def enqueue(self, job: IngestionJob) -> str: ...
    def read_batch(self, *, count: int = 10, block_ms: int = 1000) -> list[IngestionJob]: ...
    def ack(self, stream_message_id: str) -> None: ...


class InMemoryIngestionQueue:
    """In-memory FIFO queue mirroring Redis Streams enqueue/read_batch/ack semantics for tests."""

    def __init__(self) -> None:
        self._pending: deque[IngestionJob] = deque()
        self.acked_ids: list[str] = []
        self._seq = 0

    def enqueue(self, job: IngestionJob) -> str:
        self._seq += 1
        msg_id = f"{self._seq}-0"
        stored = IngestionJob(
            job_id=job.job_id,
            tenant_id=job.tenant_id,
            doc_id=job.doc_id,
            filename=job.filename,
            s3_uri=job.s3_uri,
            content_sha256=job.content_sha256,
            enqueued_at=job.enqueued_at,
            action=job.action,
            stream_message_id=msg_id,
        )
        self._pending.append(stored)
        return msg_id

    def read_batch(self, *, count: int = 10, block_ms: int = 1000) -> list[IngestionJob]:
        batch: list[IngestionJob] = []
        while self._pending and len(batch) < count:
            batch.append(self._pending.popleft())
        return batch

    def ack(self, stream_message_id: str) -> None:
        self.acked_ids.append(stream_message_id)


class RedisStreamsIngestionQueue:
    """Production Redis Streams ingestion queue (`XADD` / `XREADGROUP` / `XACK`) with lazy `redis` import."""

    def __init__(
        self,
        *,
        redis_url: str = "redis://localhost:6379/0",
        stream_name: str = DEFAULT_INGEST_STREAM,
        consumer_group: str = DEFAULT_CONSUMER_GROUP,
        consumer_name: str | None = None,
        redis_client: Any | None = None,
    ) -> None:
        self.redis_url = redis_url
        self.stream_name = stream_name
        self.consumer_group = consumer_group
        self.consumer_name = consumer_name or f"worker-{uuid.uuid4().hex[:8]}"
        self._redis = redis_client
        self._group_initialized = False

    def _get_redis(self) -> Any:
        if self._redis is None:
            import redis

            self._redis = redis.Redis.from_url(self.redis_url, decode_responses=True)
        return self._redis

    def ensure_group(self) -> None:
        if self._group_initialized:
            return
        client = self._get_redis()
        try:
            client.xgroup_create(self.stream_name, self.consumer_group, id="0", mkstream=True)
        except Exception as exc:
            if "BUSYGROUP" not in str(exc):
                raise
        self._group_initialized = True

    def enqueue(self, job: IngestionJob) -> str:
        client = self._get_redis()
        msg_id = client.xadd(self.stream_name, job.to_fields())
        return msg_id.decode("utf-8") if isinstance(msg_id, bytes) else str(msg_id)

    def read_batch(self, *, count: int = 10, block_ms: int = 1000) -> list[IngestionJob]:
        self.ensure_group()
        client = self._get_redis()
        raw = client.xreadgroup(
            groupname=self.consumer_group,
            consumername=self.consumer_name,
            streams={self.stream_name: ">"},
            count=count,
            block=block_ms,
        )
        jobs: list[IngestionJob] = []
        if not raw:
            return jobs
        for _stream, messages in raw:
            for msg_id, fields in messages:
                mid = msg_id.decode("utf-8") if isinstance(msg_id, bytes) else str(msg_id)
                jobs.append(IngestionJob.from_fields(fields, stream_message_id=mid))
        return jobs

    def ack(self, stream_message_id: str) -> None:
        self._get_redis().xack(self.stream_name, self.consumer_group, stream_message_id)


class IngestionWorker:
    """Coordinates S3/MinIO raw upload, Redis Streams job queueing, and async worker execution."""

    def __init__(
        self,
        *,
        pipeline: Any,
        object_store: RawObjectStore,
        queue: IngestionQueue,
    ) -> None:
        self.pipeline = pipeline
        self.object_store = object_store
        self.queue = queue

    def enqueue_document(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        filename: str,
        raw_bytes: bytes,
    ) -> IngestionJob:
        s3_uri = self.object_store.put_object(
            tenant_id=tenant_id,
            doc_id=doc_id,
            filename=filename,
            raw_bytes=raw_bytes,
        )
        job = IngestionJob(
            job_id=f"job-{uuid.uuid4().hex[:12]}",
            tenant_id=tenant_id,
            doc_id=doc_id,
            filename=filename,
            s3_uri=s3_uri,
            content_sha256=hashlib.sha256(raw_bytes).hexdigest(),
            enqueued_at=datetime.now(timezone.utc).isoformat(),
            action="ingest",
        )
        msg_id = self.queue.enqueue(job)
        return IngestionJob(
            job_id=job.job_id,
            tenant_id=job.tenant_id,
            doc_id=job.doc_id,
            filename=job.filename,
            s3_uri=job.s3_uri,
            content_sha256=job.content_sha256,
            enqueued_at=job.enqueued_at,
            action=job.action,
            stream_message_id=msg_id,
        )

    def enqueue_delete(self, *, tenant_id: str, doc_id: str, s3_uri: str = "") -> IngestionJob:
        job = IngestionJob(
            job_id=f"job-{uuid.uuid4().hex[:12]}",
            tenant_id=tenant_id,
            doc_id=doc_id,
            filename="",
            s3_uri=s3_uri,
            content_sha256="",
            enqueued_at=datetime.now(timezone.utc).isoformat(),
            action="delete",
        )
        msg_id = self.queue.enqueue(job)
        return IngestionJob(
            job_id=job.job_id,
            tenant_id=job.tenant_id,
            doc_id=job.doc_id,
            filename=job.filename,
            s3_uri=job.s3_uri,
            content_sha256=job.content_sha256,
            enqueued_at=job.enqueued_at,
            action=job.action,
            stream_message_id=msg_id,
        )

    def process_job(self, job: IngestionJob) -> dict[str, Any]:
        if job.action == "delete":
            summary = self.pipeline.delete_document(tenant_id=job.tenant_id, doc_id=job.doc_id)
            if job.s3_uri:
                self.object_store.delete_object(job.s3_uri)
            summary["job_id"] = job.job_id
            return summary

        raw_bytes = self.object_store.get_object(job.s3_uri)
        summary = self.pipeline.ingest_bytes(
            tenant_id=job.tenant_id,
            doc_id=job.doc_id,
            filename=job.filename,
            raw_bytes=raw_bytes,
        )
        summary["job_id"] = job.job_id
        summary["s3_uri"] = job.s3_uri
        return summary

    def run_once(self, *, count: int = 10, block_ms: int = 1000) -> list[dict[str, Any]]:
        jobs = self.queue.read_batch(count=count, block_ms=block_ms)
        results: list[dict[str, Any]] = []
        for job in jobs:
            summary = self.process_job(job)
            if job.stream_message_id:
                self.queue.ack(job.stream_message_id)
            results.append(summary)
        return results

    def run_forever(self, *, batch_size: int = 10, block_ms: int = 2000) -> None:
        logger.info("Starting Corbel ingestion worker loop (batch_size=%d)", batch_size)
        while True:
            try:
                processed = self.run_once(count=batch_size, block_ms=block_ms)
                if processed:
                    logger.info("Processed %d ingestion job(s): %s", len(processed), json.dumps(processed))
            except KeyboardInterrupt:
                logger.info("Shutting down ingestion worker.")
                return
            except Exception as exc:
                logger.exception("Ingestion worker batch failed: %s", exc)
                time.sleep(1.0)


def build_ingestion_worker(
    *,
    settings: AdapterSettings,
    pipeline: Any,
    object_store: RawObjectStore | None = None,
    queue: IngestionQueue | None = None,
) -> IngestionWorker:
    """Build production (S3 + Redis Streams) or dummy (in-memory) ingestion worker."""
    if settings.mode == "production":
        obj_store = object_store or S3ObjectStore(
            bucket=settings.s3_bucket,
            endpoint_url=settings.s3_endpoint_url,
        )
        q = queue or RedisStreamsIngestionQueue(redis_url=settings.redis_url)
    else:
        obj_store = object_store or InMemoryObjectStore(bucket=settings.s3_bucket)
        q = queue or InMemoryIngestionQueue()
    return IngestionWorker(pipeline=pipeline, object_store=obj_store, queue=q)


def main() -> None:
    from ingestion.docling_parser import IngestionPipeline
    from mcp_servers.rag_server import HybridAgenticRagEngine

    settings = AdapterSettings.from_env()
    rag_engine = HybridAgenticRagEngine(settings=settings)
    pipeline = IngestionPipeline(rag_engine=rag_engine, settings=settings)
    worker = build_ingestion_worker(settings=settings, pipeline=pipeline)
    worker.run_forever()


if __name__ == "__main__":
    main()
