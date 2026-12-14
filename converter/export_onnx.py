"""Export and validate a Hugging Face sentiment model as ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def export_model(model_name: str, output_dir: Path) -> None:
    """Export a sequence-classification model and compare its ONNX logits."""
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.to("cpu")
    model.eval()

    encoded = tokenizer(
        "The movie was surprisingly good.",
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    model_path = output_dir / "model.onnx"

    with torch.inference_mode():
        torch_logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).logits.numpy()

    torch.onnx.export(
        model,
        (input_ids, attention_mask),
        str(model_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
        dynamo=False,
    )
    tokenizer.save_pretrained(output_dir)

    onnx.checker.check_model(str(model_path))

    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    onnx_logits = session.run(
        ["logits"],
        {
            "input_ids": input_ids.numpy(),
            "attention_mask": attention_mask.numpy(),
        },
    )[0]
    max_difference = float(np.max(np.abs(torch_logits - onnx_logits)))
    print(f"Max absolute difference between PyTorch and ONNX logits: {max_difference}")


def main() -> None:
    """Parse arguments and export the selected model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-name",
        default="distilbert-base-uncased-finetuned-sst-2-english",
        help="Hugging Face model name or path",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/distilbert-sst2"),
        help="Directory for the ONNX model and tokenizer",
    )
    args = parser.parse_args()
    export_model(args.model_name, args.output_dir)


if __name__ == "__main__":
    main()