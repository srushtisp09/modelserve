import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

MODEL_DIR = Path("models/distilbert-sst2")
BATCH_SIZES = [1, 2, 4, 8, 16, 32]
SENTENCES = [
    "I loved this movie!",
    "This was terrible.",
    "The plot was dull and predictable.",
    "An absolute masterpiece from start to finish.",
    "I would not recommend this to anyone.",
    "The acting was okay, but the story felt slow.",
    "Great soundtrack and beautiful visuals throughout the whole film.",
    "Boring.",
    "A surprisingly heartfelt and funny story that kept me entertained until the very last scene.",
    "Not bad, not great, just average.",
]


def bench(threads, runs, tokenizer):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    session = ort.InferenceSession(
        str(MODEL_DIR / "model.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    input_names = {i.name for i in session.get_inputs()}
    rows = []
    for bs in BATCH_SIZES:
        texts = [SENTENCES[i % len(SENTENCES)] for i in range(bs)]
        enc = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="np")
        feed = {k: v.astype(np.int64) for k, v in enc.items() if k in input_names}
        for _ in range(5):
            session.run(None, feed)
        times = []
        for _ in range(runs):
            start = time.perf_counter()
            session.run(None, feed)
            times.append((time.perf_counter() - start) * 1000)
        mean = float(np.mean(times))
        rows.append({"batch_size": bs, "batch_ms": mean, "per_text_ms": mean / bs})
    base = rows[0]["per_text_ms"]
    for r in rows:
        r["speedup_vs_batch1"] = base / r["per_text_ms"]
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--out", default="bench/results/batch_scaling.json")
    parser.add_argument("--compare-threads", action="store_true")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    thread_values = [4, 8] if args.compare_threads else [args.threads]
    results = {}
    for t in thread_values:
        rows = bench(t, args.runs, tokenizer)
        results[str(t)] = rows
        print(f"\nThreads: {t}")
        print(f"{'batch':>6} {'batch_ms':>10} {'per_text_ms':>12} {'speedup':>8}")
        for r in rows:
            print(f"{r['batch_size']:>6} {r['batch_ms']:>10.1f} {r['per_text_ms']:>12.2f} {r['speedup_vs_batch1']:>8.2f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
