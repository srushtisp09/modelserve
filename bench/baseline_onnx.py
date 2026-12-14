"""Benchmark single-request ONNX inference for the sentiment model."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer


WARMUP_RUNS = 20
LABELS = ("NEGATIVE", "POSITIVE")
BENCHMARK_SENTENCE = "This movie was excellent and engaging."
SAMPLE_SENTENCES = (
    "I loved this movie!",
    "The plot was dull and predictable.",
    "The acting was okay, but the story felt slow.",
)


def main() -> None:
    """Run the benchmark and save its latency and prediction results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/distilbert-sst2"),
        help="Directory containing model.onnx and the saved tokenizer",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=200,
        help="Number of timed inference runs",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be greater than zero")

    model_path = args.model_dir / "model.onnx"
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir))
    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )

    encoded = tokenizer(BENCHMARK_SENTENCE, return_tensors="np")
    inputs = {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
    }

    for _ in range(WARMUP_RUNS):
        session.run(["logits"], inputs)

    latencies_ms: list[float] = []
    benchmark_start = time.perf_counter()
    for _ in range(args.runs):
        run_start = time.perf_counter()
        session.run(["logits"], inputs)
        latencies_ms.append((time.perf_counter() - run_start) * 1000)
    elapsed_seconds = time.perf_counter() - benchmark_start

    latency_values = np.asarray(latencies_ms)
    mean_ms = float(np.mean(latency_values))
    p50_ms, p95_ms, p99_ms = (
        float(value) for value in np.percentile(latency_values, [50, 95, 99])
    )
    throughput = args.runs / elapsed_seconds

    print(f"Mean latency: {mean_ms:.3f} ms")
    print(f"P50 latency: {p50_ms:.3f} ms")
    print(f"P95 latency: {p95_ms:.3f} ms")
    print(f"P99 latency: {p99_ms:.3f} ms")
    print(f"Throughput: {throughput:.2f} requests/second")

    predictions: list[dict[str, str | float]] = []
    for sentence in SAMPLE_SENTENCES:
        sample = tokenizer(sentence, return_tensors="np")
        logits = session.run(
            ["logits"],
            {
                "input_ids": sample["input_ids"],
                "attention_mask": sample["attention_mask"],
            },
        )[0][0]
        probabilities = np.exp(logits - np.max(logits))
        probabilities /= np.sum(probabilities)
        predicted_index = int(np.argmax(probabilities))
        label = LABELS[predicted_index]
        confidence = float(probabilities[predicted_index])
        predictions.append(
            {
                "sentence": sentence,
                "label": label,
                "confidence": confidence,
            }
        )
        print(f"{label} ({confidence:.4f}): {sentence}")

    results = {
        "model_dir": str(args.model_dir),
        "runs": args.runs,
        "warmup_runs": WARMUP_RUNS,
        "latency_ms": {
            "mean": mean_ms,
            "p50": p50_ms,
            "p95": p95_ms,
            "p99": p99_ms,
        },
        "throughput_requests_per_second": throughput,
        "predictions": predictions,
    }
    results_path = Path(__file__).resolve().parent / "results" / "baseline.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()