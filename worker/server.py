"""FastAPI server for batched ONNX sentiment inference."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel, Field, StrictStr
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from starlette.concurrency import run_in_threadpool
from starlette.responses import Response
from transformers import AutoTokenizer, PreTrainedTokenizerBase


LABELS = ("NEGATIVE", "POSITIVE")
logger = logging.getLogger(__name__)

TextBatch = Annotated[list[StrictStr], Field(min_length=1, max_length=64)]

REGISTRY = CollectorRegistry()
REQUEST_COUNT = Counter(
    "inference_requests_total",
    "Number of valid prediction requests",
    registry=REGISTRY,
)
REQUEST_LATENCY = Histogram(
    "inference_request_latency_seconds",
    "Time spent processing prediction requests",
    registry=REGISTRY,
)
BATCH_SIZE = Histogram(
    "inference_batch_size",
    "Number of texts in prediction requests",
    buckets=(1, 2, 4, 8, 16, 32, 64),
    registry=REGISTRY,
)
WARMUP_DURATION = Gauge(
    "worker_warmup_seconds",
    "Time spent warming up the model during application startup",
    registry=REGISTRY,
)


class PredictRequest(BaseModel):
    """Validated request containing one to 64 texts."""

    texts: TextBatch


class Prediction(BaseModel):
    """Predicted sentiment and its probability."""

    label: str
    score: float


class PredictResponse(BaseModel):
    """Batch predictions and request latency."""

    results: list[Prediction]
    latency_ms: float


class HealthResponse(BaseModel):
    """Model identity and readiness status."""

    model_name: str
    status: str


def infer_batch(
    texts: list[str],
    tokenizer: PreTrainedTokenizerBase,
    session: ort.InferenceSession,
) -> list[Prediction]:
    """Tokenize and infer a padded batch, returning labels and probabilities."""
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        return_tensors="np",
    )
    logits = session.run(
        ["logits"],
        {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
        },
    )[0]
    probabilities = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probabilities /= np.sum(probabilities, axis=1, keepdims=True)
    predicted_indices = np.argmax(probabilities, axis=1)
    return [
        Prediction(
            label=LABELS[int(index)],
            score=float(probabilities[row, index]),
        )
        for row, index in enumerate(predicted_indices)
    ]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Load the tokenizer and ONNX session when the application starts."""
    model_dir = Path(os.environ.get("MODEL_DIR", "models/distilbert-sst2"))
    thread_count = int(os.environ.get("ORT_THREADS", "4"))
    if thread_count < 1:
        raise ValueError("ORT_THREADS must be a positive integer")

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = thread_count
    app.state.session = ort.InferenceSession(
        str(model_dir / "model.onnx"),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    app.state.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    app.state.model_name = model_dir.name

    short_sentence = "A short dummy sentence warms up the model."
    long_sentence = (
        "This is a deliberately longer dummy sentence for startup warm-up, "
        "designed to exercise tokenization, truncation settings, padding, "
        "inference, probability normalization, and sentiment label mapping "
        "across a batch. It uses ordinary harmless language and is repeated "
        "during initialization so the first real prediction request does "
        "not pay the one-time model execution cost. These words ensure a "
        "substantially longer input while staying comfortably within the "
        "model's supported context window."
    )
    warmup_start = time.perf_counter()
    for batch_size in (1, 2, 8, 32):
        for repetition in range(3):
            if batch_size == 1:
                texts = [
                    short_sentence if repetition % 2 == 0 else long_sentence
                ]
            else:
                texts = [
                    short_sentence if index % 2 == 0 else long_sentence
                    for index in range(batch_size)
                ]
            infer_batch(texts, app.state.tokenizer, app.state.session)
    warmup_seconds = time.perf_counter() - warmup_start
    WARMUP_DURATION.set(warmup_seconds)
    logger.info("Model warm-up completed in %.3f seconds", warmup_seconds)

    yield


app = FastAPI(lifespan=lifespan)


@app.post("/predict", response_model=PredictResponse)
async def predict(payload: PredictRequest) -> PredictResponse:
    """Return sentiment predictions for a single padded text batch."""
    REQUEST_COUNT.inc()
    BATCH_SIZE.observe(len(payload.texts))
    start_time = time.perf_counter()
    try:
        results = await run_in_threadpool(
            infer_batch,
            payload.texts,
            app.state.tokenizer,
            app.state.session,
        )
    finally:
        elapsed_seconds = time.perf_counter() - start_time
        REQUEST_LATENCY.observe(elapsed_seconds)

    return PredictResponse(
        results=results,
        latency_ms=elapsed_seconds * 1000,
    )


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Report the loaded model and readiness status."""
    return HealthResponse(model_name=app.state.model_name, status="ok")


@app.get("/metrics")
async def metrics() -> Response:
    """Expose inference metrics in Prometheus text format."""
    return Response(
        content=generate_latest(REGISTRY),
        media_type=CONTENT_TYPE_LATEST,
    )