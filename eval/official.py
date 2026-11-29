"""Report every model on the FLARE FiQA-SA test split from the saved fresh_fiqa scores.

Run from the repo root: python eval/official.py   (writes eval/official_fiqasa.json)

Every row of that split is a FiQA 2018 sentence that is already in the frozen fresh_fiqa
set, so no model is run here: each row reuses the stored logits of its fresh_fiqa match
(eval/official_fiqasa_test.json) and is scored against the split's own label. This is a
re-slice of an already scored set with the benchmark's labels, not a new held-out set.
Argmax is unchanged by temperature, so the app temperatures do not affect these numbers.
"""
import json
from pathlib import Path

import numpy as np

if __package__:
    from .neg_bias_eval import LABELS, matrix, metrics
else:
    from neg_bias_eval import LABELS, matrix, metrics

EVAL = Path(__file__).resolve().parent
MODELS = ["minilm", "deberta", "prosusai_finbert", "finbert_tone", "distilroberta_fin"]


def _wilson(k, n, z=1.959964):
    p = k / n
    center = p + z**2 / (2 * n)
    radius = z * (p * (1 - p) / n + z**2 / (4 * n**2))**0.5
    return [float((center - radius) / (1 + z**2 / n)), float((center + radius) / (1 + z**2 / n))]


def report(eval_dir=EVAL):
    split = json.loads((Path(eval_dir) / "official_fiqasa_test.json").read_text())
    rows = split["rows"]
    index = np.array([r["fresh_index"] for r in rows])
    gold = np.array([LABELS.index(r["label"]) for r in rows])
    out = dict(source=split["source"], n=len(rows), labels={lab: int((gold == i).sum()) for i, lab in enumerate(LABELS)},
               models={})
    for short in MODELS:
        data = json.loads((Path(eval_dir) / "scores" / "fresh" / f"{short}.json").read_text())
        fresh = data["sets"]["fresh_fiqa"]
        order = np.array([LABELS.index(data["id2label"][str(i)].lower()) for i in range(3)])
        pred = order[np.asarray(fresh["logits"], dtype=float)[index].argmax(axis=1)]
        cm = matrix(gold, pred)
        values, _, _, f1 = metrics(cm)
        support = cm.sum(axis=1)
        out["models"][short] = dict(accuracy=float(values[0]), accuracy_ci=_wilson(int(cm.trace()), len(gold)),
                                    macro_f1=float(values[1]), weighted_f1=float((f1 * support).sum() / support.sum()))
        if "label_agreement" not in out:
            ours = np.array([LABELS.index(fresh["gold"][i]) for i in index])
            out["label_agreement"] = int((ours == gold).sum())
    return out


if __name__ == "__main__":
    (EVAL / "official_fiqasa.json").write_text(json.dumps(report(), indent=2) + "\n")
