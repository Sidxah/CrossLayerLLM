"""Stage 3 - perplexity: how much does quantization damage the model?

Perplexity measures how well the model predicts a real text: it is
exp(average of -log p(correct next token)). Lower is better, and a model that
quantization has damaged predicts worse, so its perplexity goes up.

The text is the test split of WikiText-2, cut into windows of 2048 tokens
that do not overlap (the protocol of the GPTQ and AWQ papers).

Usage:
    python -m crosslayer.perplexity --model Qwen/Qwen2.5-1.5B-Instruct --quantize 4bit
"""

import argparse
import csv
import math
from pathlib import Path

import torch
from datasets import load_dataset

from crosslayer.bench import load_model, pick_device

WINDOW = 2048


@torch.inference_mode()
def perplexity(model, tokenizer):
    lines = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]
    ids = tokenizer("\n\n".join(lines), return_tensors="pt").input_ids.to(model.device)

    total_loss, total_tokens = 0.0, 0
    for start in range(0, ids.shape[1] - WINDOW + 1, WINDOW):
        window = ids[:, start:start + WINDOW]
        # The loss is computed in FP32: a sum over 2047 tokens is not safe in FP16.
        logits = model(input_ids=window).logits.float()
        # Position i predicts token i + 1.
        loss = torch.nn.functional.cross_entropy(logits[0, :-1], window[0, 1:], reduction="sum")
        total_loss += loss.item()
        total_tokens += WINDOW - 1
    return math.exp(total_loss / total_tokens), total_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--quantize", choices=["int8", "4bit"], help="quantize the weights (default: FP16)")
    args = parser.parse_args()

    tokenizer, model = load_model(args.model, pick_device(), args.quantize)
    value, tokens = perplexity(model, tokenizer)
    row = {"model": args.model,
           "dtype": args.quantize or str(model.dtype).removeprefix("torch."),
           "weights_gb": model.get_memory_footprint() / 1e9,
           "perplexity": value, "tokens": tokens}
    print(row)

    # One line per run, added to the same file.
    out = Path("results") / "perplexity.csv"
    out.parent.mkdir(exist_ok=True)
    is_new = not out.exists()
    with open(out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
