"""Measure warm CPU inference for the two app models."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np


KNOWN_CASES = [
    "The stock closed flat at 12.40 dollars",
    "Shares were unchanged at 12.40 dollars at the close",
    "The company will report earnings on Tuesday",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import app
    import torch
    import transformers

    examples = app._EXAMPLES + [
        "Revenue fell as demand weakened",
        "The bank raised its dividend",
        "Operating costs increased last quarter",
        "The company renewed its credit facility",
        "Exports rose faster than expected",
        "Bond yields were unchanged at the close",
    ]
    result = dict(hardware=os.environ.get("HARDWARE", "unknown"), torch_threads=torch.get_num_threads(),
                  versions=dict(python=platform.python_version(), torch=torch.__version__,
                                transformers=transformers.__version__), models={})
    for choice, cfg in app._MODELS.items():
        tok, model, labels = app._load(choice)
        classify_args = (tok, model, labels, cfg["temperature"], cfg["calibrated"])
        for sentence in examples[:3]:
            app._classify_one(sentence, *classify_args)
        times = []
        for sentence in examples * 5:
            start = time.perf_counter()
            probs, decision = app._classify_one(sentence, *classify_args)
            times.append((time.perf_counter() - start) * 1000)
            if probs is None:
                raise RuntimeError(decision)
        result["models"][cfg["repo"]] = dict(median_ms=float(np.median(times)),
                                             p90_ms=float(np.percentile(times, 90)), n=len(times))
        for sentence in KNOWN_CASES:
            _, decision = app._classify_one(sentence, *classify_args)
            print(f"CASE {choice} | {sentence} | {' '.join(decision.splitlines())}")
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
