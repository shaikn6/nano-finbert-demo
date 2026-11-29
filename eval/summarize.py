"""Summarize saved per-row scores. Run from eval/: python summarize.py"""
import json
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

if __package__:
    from .neg_bias_eval import LABELS, TEST, VAL, bootstrap, metrics, predict, report
    from .render_readme import MODEL_NAMES
else:
    from neg_bias_eval import LABELS, TEST, VAL, bootstrap, metrics, predict, report
    from render_readme import MODEL_NAMES


def _wilson(k, n):
    z = 1.959964
    p = k / n
    center = p + z**2 / (2 * n)
    radius = z * (p * (1 - p) / n + z**2 / (4 * n**2))**0.5
    scale = 1 + z**2 / n
    return [float((center - radius) / scale), float((center + radius) / scale)]


def _f1_ci(cm, n):
    rng = np.random.default_rng(0)
    draws = rng.multinomial(n, cm.ravel() / n, size=2000)
    f1 = [metrics(counts.reshape(3, 3))[0][1] for counts in draws]
    return np.percentile(f1, [2.5, 97.5]).tolist()


def _fit_temperature(gold, logits, to_canonical):
    targets = np.argsort(to_canonical)[gold]
    rows = np.arange(len(gold))
    grid = np.round(np.arange(0.05, 5.0001, 0.01), 2)
    # Center logits before exponentiating to keep NLL stable at small temperatures.
    centered = logits - logits.max(axis=1, keepdims=True)
    losses = []
    for t in grid:
        z = centered / t
        losses.append((np.log(np.exp(z).sum(axis=1)) - z[rows, targets]).mean())
    return float(grid[np.argmin(losses)])


FRESH = ["fresh_fiqa", "fresh_semeval", "fresh_nosible"]
SET_INFO = {
    "test_pb": dict(status="tuned", display="PhraseBank AllAgree test"),
    "test_tw": dict(status="tuned", display="Finance tweets (validation file)"),
    "test_jb": dict(status="tuned", display="Press-release headlines"),
    "test_sf": dict(status="tuned", display="SEntFiN news headlines"),
    "fresh_fiqa": dict(status="frozen-new", display="FiQA 2018 posts and headlines"),
    "fresh_semeval": dict(status="frozen-new", display="SemEval-2017 headlines"),
    "fresh_nosible": dict(status="frozen-new", display="NOSIBLE news snippets (machine-labelled)"),
}


def _mcnemar_p(b, c):
    return min(1.0, 2 * sum(comb(b + c, i) for i in range(min(b, c) + 1)) / 2**(b + c))


def _holm(ps):
    adjusted = [0.0] * len(ps)
    running = 0.0
    for rank, index in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        running = max(running, min(1.0, (len(ps) - rank) * ps[index]))
        adjusted[index] = running
    return adjusted


def _score_arrays(data, name):
    rows = data["sets"][name]
    gold = np.array([LABELS.index(label) for label in rows["gold"]])
    logits = np.asarray(rows["logits"], dtype=float)
    order = np.array([LABELS.index(data["id2label"][str(i)].lower()) for i in range(3)])
    return gold, logits, order


def _pair(name, a, b, first, second):
    x, y = first["sets"][name], second["sets"][name]
    if x["text_sha1"] != y["text_sha1"] or x["gold"] != y["gold"]:
        raise ValueError(f"{name}: rows differ between {a} and {b}")
    gold, logits_a, order_a = _score_arrays(first, name)
    _, logits_b, order_b = _score_arrays(second, name)
    pred_a = order_a[logits_a.argmax(axis=1)]
    pred_b = order_b[logits_b.argmax(axis=1)]
    right_a, right_b = pred_a == gold, pred_b == gold
    a_only = int((right_a & ~right_b).sum())
    b_only = int((right_b & ~right_a).sum())
    diff = bootstrap(gold, pred_b, pred_a)
    return dict(set=name, a=a, b=b, n=len(gold), a_only=a_only, b_only=b_only,
                mcnemar_p=_mcnemar_p(a_only, b_only), acc_diff=diff["accuracy"]["point"],
                acc_diff_ci=diff["accuracy"]["ci"], f1_diff=diff["macro_f1"]["point"],
                f1_diff_ci=diff["macro_f1"]["ci"])


def _summarize_model(files, short):
    model = dict(short=short, temperature=1.0, calibrated=False,
                 temperature_source="published model, not calibrated here", sets={})

    def at_temperature(gold, logits, order, temperature):
        pred, conf = predict(logits / temperature, 0, int(np.flatnonzero(order == 0)[0]))
        return report(gold, order[pred], conf)

    if short in ("minilm", "deberta") and "tuned" in files:
        val = [_score_arrays(files["tuned"], name) for name in VAL]
        gold = np.concatenate([row[0] for row in val])
        logits = np.concatenate([row[1] for row in val])
        order = val[0][2]
        ece_t1 = at_temperature(gold, logits, order, 1.0)["ece"]
        temperature = _fit_temperature(gold, logits, order)
        ece = at_temperature(gold, logits, order, temperature)["ece"]
        model.update(temperature=temperature, calibrated=ece < ece_t1,
                     temperature_source="fitted by NLL on the pooled validation slices (never a test or fresh set)",
                     validation_ece={"T=1": ece_t1, "used": ece})

    if short == "minilm" and "tuned" in files:
        model["previous_fit"] = dict(temperature=0.307, sets={}, source=(
            "fitted earlier on half of the tweet file that is also the tweet test set; split not recorded"
        ))
    for group, names in (("tuned", TEST), ("fresh", FRESH)):
        if group not in files:
            continue
        for name in names:
            args = _score_arrays(files[group], name)
            result = at_temperature(*args, model["temperature"])
            cm = np.asarray(result["confusion_matrix"])
            n = result["n"]
            row = {key: result[key] for key in ("n", "accuracy", "macro_f1", "ece",
                   "abstain_coverage", "abstain_accuracy", "confusion_matrix")}
            row.update(accuracy_ci=_wilson(cm.trace(), n), macro_f1_ci=_f1_ci(cm, n),
                       ece_T1=at_temperature(*args, 1.0)["ece"], status=SET_INFO[name]["status"])
            model["sets"][name] = row
            if group == "tuned" and "previous_fit" in model:
                old = at_temperature(*args, 0.307)
                model["previous_fit"]["sets"][name] = {
                    key: old[key] for key in ("ece", "abstain_coverage", "abstain_accuracy")
                }
    return model


def summarize(scores_dir) -> dict:
    result = dict(note=(
        "Per-row scores under this Space's pinned libraries, with a 256-token limit. "
        "Accuracy CI uses Wilson 95%. Macro-F1 CI uses the 2.5 and 97.5 percentiles "
        "of 2,000 multinomial resamples of the confusion matrix (seed 0). "
        "ECE uses 15 equal-width bins at the model's app temperature. "
        "Exact McNemar p-values are given unadjusted and Holm-adjusted over all paired tests "
        "(every model pair on every set) as one family."
    ), versions={}, models={}, sets=SET_INFO, pairs=[], missing=[])
    files = {short: {} for short in MODEL_NAMES}
    for short in files:
        for group, directory in (("tuned", Path(scores_dir)), ("fresh", Path(scores_dir) / "fresh")):
            path = directory / f"{short}.json"
            if not path.exists():
                result["missing"].append(f"{short}:{group}")
                continue
            files[short][group] = json.loads(path.read_text())
        if files[short]:
            data = next(iter(files[short].values()))
            if not result["versions"]:
                result["versions"] = data["versions"]
            result["models"][data["model"]] = _summarize_model(files[short], short)
    for group, names in (("tuned", TEST), ("fresh", FRESH)):
        for name in names:
            for a, b in combinations((short for short in files if group in files[short]), 2):
                result["pairs"].append(_pair(name, a, b, files[a][group], files[b][group]))
    pairs = result["pairs"]
    for pair, adjusted in zip(pairs, _holm([pair["mcnemar_p"] for pair in pairs])):
        pair["mcnemar_p_holm"] = adjusted
    result["missing"].sort()
    return result


def main():
    directory = Path(__file__).resolve().parent
    path = directory / "results.json"
    results = json.loads(path.read_text())
    results["space_rescore"] = summarize(directory / "scores")
    path.write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
