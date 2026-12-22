import json
import shutil
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoTokenizer

SRC = Path("models/distilbert-sst2")
DST = Path("models/distilbert-sst2-int8")
THREADS = 4
RUNS = 50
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

DST.mkdir(parents=True, exist_ok=True)
quantize_dynamic(str(SRC / "model.onnx"), str(DST / "model.onnx"), weight_type=QuantType.QInt8)
for f in SRC.iterdir():
    if f.is_file() and f.suffix != ".onnx" and not f.name.endswith(".onnx.data"):
        shutil.copy(f, DST / f.name)

tok = AutoTokenizer.from_pretrained(str(SRC))


def make_session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = THREADS
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def make_feed(session, batch_size):
    names = {i.name for i in session.get_inputs()}
    texts = [SENTENCES[i % len(SENTENCES)] for i in range(batch_size)]
    enc = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="np")
    return {k: v.astype(np.int64) for k, v in enc.items() if k in names}


def median_ms(session, feed):
    for _ in range(10):
        session.run(None, feed)
    times = []
    for _ in range(RUNS):
        start = time.perf_counter()
        session.run(None, feed)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


fp32 = make_session(SRC / "model.onnx")
int8 = make_session(DST / "model.onnx")

results = {"size_mb": {
    "fp32": round((SRC / "model.onnx").stat().st_size / 1e6, 1),
    "int8": round((DST / "model.onnx").stat().st_size / 1e6, 1),
}, "latency": []}
print(f"Model size: fp32 {results['size_mb']['fp32']} MB, int8 {results['size_mb']['int8']} MB")
print(f"\n{'batch':>6} {'fp32_ms':>10} {'int8_ms':>10} {'speedup':>8}")
for bs in [1, 8]:
    a = median_ms(fp32, make_feed(fp32, bs))
    b = median_ms(int8, make_feed(int8, bs))
    b2 = median_ms(int8, make_feed(int8, bs))
    a2 = median_ms(fp32, make_feed(fp32, bs))
    fp, q = (a + a2) / 2, (b + b2) / 2
    results["latency"].append({"batch_size": bs, "fp32_ms": fp, "int8_ms": q, "speedup": fp / q})
    print(f"{bs:>6} {fp:>10.1f} {q:>10.1f} {fp / q:>8.2f}")

feed_a = make_feed(fp32, len(SENTENCES))
feed_b = make_feed(int8, len(SENTENCES))
la = fp32.run(None, feed_a)[0]
lb = int8.run(None, feed_b)[0]
agree = float((la.argmax(1) == lb.argmax(1)).mean())
results["agreement_on_samples"] = agree
results["max_abs_logit_diff"] = float(np.abs(la - lb).max())
print(f"\nPrediction agreement on {len(SENTENCES)} sample sentences: {agree * 100:.0f}%")
print(f"Max logit difference: {results['max_abs_logit_diff']:.3f}")

Path("bench/results").mkdir(parents=True, exist_ok=True)
Path("bench/results/int8.json").write_text(json.dumps(results, indent=2))
print("Saved to bench/results/int8.json")
