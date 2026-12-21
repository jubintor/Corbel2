"""Production-ready OpenTelemetry instrumentation (Traces, Metrics, Logs via OTLP).

Activates automatically whenever `OTEL_EXPORTER_OTLP_ENDPOINT` is configured
(e.g. `http://otel-lgtm:4318` locally, or any OTLP-compatible collector / SaaS
such as Grafana Cloud, Datadog, Honeycomb, SigNoz, or Cloud Trace in production).
When unset, initialization is a clean no-op so unit tests incur zero overhead.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

logger = logging.getLogger("corbel.telemetry")
_INITIALIZED = False


class _OpenInferenceOnlySpanProcessor:
    """SpanProcessor wrapper that forwards only OpenInference LLM/Agent/Tool/RAG spans to Phoenix.

    Keeps Arize Phoenix focused on AI traces while Grafana LGTM receives full infrastructure
    (FastAPI, Postgres, Redis, HTTPX) + AI traces.
    """

    def __init__(self, delegate: Any) -> None:
        self._delegate = delegate

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        self._delegate.on_start(span, parent_context)

    def on_end(self, span: Any) -> None:
        attrs = getattr(span, "attributes", None) or {}
        if "openinference.span.kind" in attrs:
            self._delegate.on_end(span)

    def shutdown(self) -> None:
        self._delegate.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return bool(self._delegate.force_flush(timeout_millis))


def _sync_default_prompt_to_phoenix(phoenix_endpoint: str, phoenix_api_key: str) -> None:
    """Register Corbel's default system prompt in Arize Phoenix Prompt Hub if not yet present."""
    try:
        from phoenix.client import Client
        from phoenix.client.types import PromptVersion
        from core.engine import DEFAULT_SYSTEM_PROMPT

        client = Client(base_url=phoenix_endpoint, api_key=phoenix_api_key or None)
        prompt_name = "corbel-system-prompt"
        try:
            existing = client.prompts.get(prompt_identifier=prompt_name)
            if existing is not None:
                return
        except Exception:
            pass

        raw_model = os.getenv("DEEPAGENTS_MODEL", "google_genai:gemini-3.5-flash-lite").strip()
        if ":" in raw_model:
            prov_prefix, model_name = raw_model.split(":", 1)
        else:
            prov_prefix, model_name = "openai", raw_model
        provider_map = {
            "google_genai": "GOOGLE",
            "google_vertexai": "GOOGLE",
            "openai": "OPENAI",
            "azure_openai": "AZURE_OPENAI",
            "anthropic": "ANTHROPIC",
            "bedrock": "AWS",
            "bedrock_converse": "AWS",
            "aws": "AWS",
        }
        model_provider = provider_map.get(prov_prefix.lower(), "OPENAI")

        client.prompts.create(
            name=prompt_name,
            prompt_description="Corbel governed enterprise AI assistant system prompt",
            version=PromptVersion(
                [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": "{{user_message}}"},
                ],
                model_name=model_name,
                model_provider=model_provider,  # type: ignore[arg-type]
                template_format="MUSTACHE",
            ),
        )
        logger.info("Synced '%s' to Arize Phoenix Prompt Hub.", prompt_name)
    except Exception as exc:
        logger.debug("Skipping Phoenix prompt sync: %s", exc)


def setup_telemetry(app: Any) -> bool:
    """Configure OTLP traces, metrics, and structured logs for FastAPI and dependencies."""
    global _INITIALIZED
    if _INITIALIZED:
        return True

    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip().rstrip("/")
    phoenix_endpoint = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "").strip().rstrip("/")
    if not endpoint and not phoenix_endpoint:
        return False

    try:
        from opentelemetry import metrics, trace
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError as exc:
        logger.warning("OpenTelemetry packages not installed; skipping OTLP setup: %s", exc)
        return False

    try:
        from opentelemetry.exporter.otlp.proto.http.log_exporter import OTLPLogExporter
        from opentelemetry.instrumentation.logging.handler import LoggingHandler
        from opentelemetry.logs import set_logger_provider
        from opentelemetry.sdk.logs import LoggerProvider
        from opentelemetry.sdk.logs.export import BatchLogRecordProcessor
    except ImportError:
        try:
            from opentelemetry._logs import set_logger_provider  # type: ignore[no-redef]
            from opentelemetry.exporter.otlp.proto.http._log_exporter import (  # type: ignore[no-redef]
                OTLPLogExporter,
            )
            from opentelemetry.sdk._logs import (  # type: ignore[no-redef]
                LoggerProvider,
                LoggingHandler,
            )
            from opentelemetry.sdk._logs.export import (  # type: ignore[no-redef]
                BatchLogRecordProcessor,
            )
        except ImportError:
            OTLPLogExporter = None  # type: ignore[assignment]
            LoggingHandler = None  # type: ignore[assignment]
            set_logger_provider = None  # type: ignore[assignment]
            LoggerProvider = None  # type: ignore[assignment]
            BatchLogRecordProcessor = None  # type: ignore[assignment]

    service_name = os.getenv("OTEL_SERVICE_NAME", "corbel-api").strip() or "corbel-api"
    environment = os.getenv("CORBEL_ENV", "production").strip() or "production"
    phoenix_project = os.getenv("PHOENIX_PROJECT_NAME", "corbel-runtime").strip() or "corbel-runtime"
    resource = Resource.create(
        {
            "service.name": service_name,
            "service.version": getattr(app, "version", "0.17.0"),
            "deployment.environment": environment,
            "openinference.project.name": phoenix_project,
        }
    )

    # 1. Traces (Grafana LGTM / generic OTLP + optional Arize Phoenix LLM traces)
    tracer_provider = TracerProvider(resource=resource)
    if endpoint:
        tracer_provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces"))
        )
    if phoenix_endpoint:
        phoenix_headers: dict[str, str] = {}
        phoenix_api_key = os.getenv("PHOENIX_API_KEY", "").strip()
        if phoenix_api_key:
            phoenix_headers["authorization"] = f"Bearer {phoenix_api_key}"
        phoenix_processor = BatchSpanProcessor(
            OTLPSpanExporter(
                endpoint=f"{phoenix_endpoint}/v1/traces",
                headers=phoenix_headers or None,
            )
        )
        tracer_provider.add_span_processor(_OpenInferenceOnlySpanProcessor(phoenix_processor))
        threading.Thread(
            target=_sync_default_prompt_to_phoenix,
            args=(phoenix_endpoint, phoenix_api_key),
            daemon=True,
        ).start()
    trace.set_tracer_provider(tracer_provider)

    # 2. Metrics & Logs (when OTLP collector endpoint is configured)
    if endpoint:
        metric_reader = PeriodicExportingMetricReader(
            OTLPMetricExporter(endpoint=f"{endpoint}/v1/metrics"),
            export_interval_millis=15000,
        )
        meter_provider = MeterProvider(resource=resource, metric_readers=[metric_reader])
        metrics.set_meter_provider(meter_provider)

        if LoggerProvider and BatchLogRecordProcessor and OTLPLogExporter and set_logger_provider and LoggingHandler:
            logger_provider = LoggerProvider(resource=resource)
            logger_provider.add_log_record_processor(
                BatchLogRecordProcessor(OTLPLogExporter(endpoint=f"{endpoint}/v1/logs"))
            )
            set_logger_provider(logger_provider)
            otel_log_handler = LoggingHandler(level=logging.INFO, logger_provider=logger_provider)
            logging.getLogger().addHandler(otel_log_handler)
            logging.getLogger("uvicorn.error").addHandler(otel_log_handler)

        try:
            from opentelemetry.instrumentation.logging import LoggingInstrumentor

            LoggingInstrumentor().instrument(set_logging_format=False)
        except Exception:
            pass

    # 3. Auto-instrument FastAPI, LangChain/LangGraph (OpenInference), & outbound clients
    FastAPIInstrumentor.instrument_app(
        app,
        excluded_urls="/health",
    )

    try:
        from openinference.instrumentation.langchain import LangChainInstrumentor

        LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
    except Exception as exc:
        logger.debug("OpenInference LangChainInstrumentor skipped: %s", exc)

    for module_name, cls_name in (
        ("opentelemetry.instrumentation.httpx", "HTTPXClientInstrumentor"),
        ("opentelemetry.instrumentation.redis", "RedisInstrumentor"),
        ("opentelemetry.instrumentation.psycopg", "PsycopgInstrumentor"),
    ):
        try:
            mod = __import__(module_name, fromlist=[cls_name])
            getattr(mod, cls_name)().instrument()
        except Exception as exc:
            logger.debug("Optional OTel instrumentor %s skipped: %s", cls_name, exc)

    _INITIALIZED = True
    logging.getLogger("uvicorn.error").info(
        "OpenTelemetry enabled (service=%s, otlp=%s, phoenix=%s)",
        service_name,
        endpoint or "disabled",
        phoenix_endpoint or "disabled",
    )
    return True
