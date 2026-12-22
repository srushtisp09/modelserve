import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from datasets import load_dataset
from transformers import AutoTokenizer

SRC = Path("models/distilbert-sst2")
DST = Path("models/distilbert-sst2-int8")
BATCH = 32

ds = load_dataset("nyu-mll/glue", "sst2", split="validation")
texts = list(ds["sentence"])
labels = np.array(ds["label"])
tok = AutoTokenizer.from_pretrained(str(SRC))


def make_session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def predict(sess):
    names = {i.name for i in sess.get_inputs()}
    preds = []
    for i in range(0, len(texts), BATCH):
        enc = tok(texts[i:i + BATCH], padding=True, truncation=True, max_length=128, return_tensors="np")
        feed = {k: v.astype(np.int64) for k, v in enc.items() if k in names}
        preds.extend(sess.run(None, feed)[0].argmax(1).tolist())
    return np.array(preds)


p32 = predict(make_session(SRC / "model.onnx"))
p8 = predict(make_session(DST / "model.onnx"))
acc32 = float((p32 == labels).mean())
acc8 = float((p8 == labels).mean())
agree = float((p32 == p8).mean())

result = {
    "n_examples": len(texts),
    "fp32_accuracy": acc32,
    "int8_accuracy": acc8,
    "accuracy_drop_points": (acc32 - acc8) * 100,
    "fp32_int8_agreement": agree,
}
print(json.dumps(result, indent=2))
Path("bench/results/accuracy.json").write_text(json.dumps(result, indent=2))
