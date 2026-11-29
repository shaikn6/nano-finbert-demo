"""Render the README tables from saved evaluation results."""
import json
from pathlib import Path

OFFICIAL_PATH = Path(__file__).resolve().parent / "official_fiqasa.json"


MODEL_NAMES = {
    "minilm": "MiniLM 33M",
    "deberta": "DeBERTa-large 435M",
    "prosusai_finbert": "ProsusAI/finbert",
    "finbert_tone": "finbert-tone",
    "distilroberta_fin": "distilroberta-fin",
}
TRAINING_NOTES = (
    "ProsusAI/finbert and mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis "
    "were fine-tuned on Financial PhraseBank. Both likely saw PhraseBank test sentences, "
    "so their PhraseBank rows are optimistic. yiyanghkust/finbert-tone was fine-tuned "
    "on 10,000 analyst-report sentences, with no known overlap. None of the five models "
    "is known to have trained on FiQA, SemEval-2017 or NOSIBLE. Fresh sets were text-checked "
    "against the app models' training data only. NOSIBLE labels are machine-made by a multi-stage "
    "LLM pipeline per its dataset card. FiQA and SemEval labels use continuous scores cut at −0.1 and 0.1."
)

FRESH_RUNS = (
    "Run history on the three frozen sets: DeBERTa-large was scored once. MiniLM, "
    "ProsusAI/finbert and finbert-tone were scored twice with the same code: the first job "
    "finished them, was cancelled by a credit outage while scoring distilroberta-fin, and "
    "its score files never left the job; its log shows only progress lines, so no number "
    "from it was seen. All four were then scored once more in one job, and that run is the one reported."
)


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def missing_note(rescore):
    groups = {"tuned": "tuned sets", "fresh": "frozen-new sets"}
    missing = [f"{MODEL_NAMES[short]} ({groups[group]})"
               for short, group in (item.split(":") for item in rescore["missing"])]
    return "Not scored yet (scoring jobs were stopped): " + ", ".join(missing) + "." if missing else ""


def accuracy_ci(row):
    lo, hi = row["accuracy_ci"]
    return f"{row['accuracy']:.2%} [{lo * 100:.1f}, {hi * 100:.1f}]"


def kept(row):
    acc = row["abstain_accuracy"]
    return f"{row['abstain_coverage']:.0%} · " + (f"{acc:.1%}" if acc is not None else "—")


def accuracy(results):
    rescore = results["space_rescore"]
    by_short = {model["short"]: model["sets"] for model in rescore["models"].values()}
    rows = []
    for name, info in rescore["sets"].items():
        scores = [by_short.get(short, {}).get(name) for short in MODEL_NAMES]
        n = next((row["n"] for row in scores if row), "—")
        best = max((row["accuracy"] for row in scores if row), default=None)
        cells = []
        for row in scores:
            cell = f"{accuracy_ci(row)} / {row['macro_f1']:.3f}" if row else "—"
            cells.append(f"**{cell}**" if row and row["accuracy"] == best else cell)
        rows.append([info["display"], info["status"], f"{n:,}" if isinstance(n, int) else n, *cells])
    return "\n\n".join(filter(None, [
        table(["Set", "Status", "n", *MODEL_NAMES.values()], rows), missing_note(rescore)
    ]))


def signed(x, places):
    formatted = f"{x:+.{places}f}"
    return formatted.replace("-", "+", 1) if float(formatted) == 0 else formatted


def paired_interval(pair, sign=1):
    lo, hi = pair["acc_diff_ci"][::sign]
    point = signed(sign * pair["acc_diff"] * 100, 1)
    return f"{point} [{signed(sign * lo * 100, 1)}, {signed(sign * hi * 100, 1)}]"


def p_text(p):
    return "p<0.001" if p < 0.001 else f"p={p:.2g}"


def holm_text(p):
    return "<0.001" if p < 0.001 else f"{p:.2g}"


def pairs(results):
    rescore = results["space_rescore"]
    sets = rescore["sets"]
    lookup = {(p["set"], p["a"], p["b"]): p for p in rescore["pairs"]}
    rows = []
    for i, (a, label_a) in enumerate(MODEL_NAMES.items()):
        for b, label_b in list(MODEL_NAMES.items())[i + 1:]:
            row = [f"{label_a} − {label_b}"]
            for name in sets:
                pair = lookup.get((name, a, b))
                row.append(f"{paired_interval(pair)} {p_text(pair['mcnemar_p'])}"
                           f" · Holm {holm_text(pair['mcnemar_p_holm'])}" if pair else "—")
            rows.append(row)
    return ("Accuracy difference (first minus second model, points) with paired bootstrap 95% CI, "
            "exact McNemar p unadjusted, and Holm-adjusted p over all "
            f"{len(rescore['pairs'])} paired tests in this table.\n\n"
            + table(["Pair", *(info["display"] for info in sets.values())], rows))


def calibration(results):
    rescore = results["space_rescore"]
    models = {model["short"]: model for model in rescore["models"].values()}
    mini, large = (models.get(short, {}) for short in ("minilm", "deberta"))
    rows = []
    for name, info in rescore["sets"].items():
        row = [info["display"]]
        for model in (mini, large):
            score = model.get("sets", {}).get(name)
            row.extend([f"{score['ece_T1']:.3f} → {score['ece']:.3f}", kept(score)]
                       if score else ["—", "—"])
        old = mini.get("previous_fit", {}).get("sets", {}).get(name)
        row.append(f"{old['ece']:.3f} · {kept(old)}" if old else "—")
        rows.append(row)
    return table(["Set", "MiniLM ECE (T=1 → fitted)", "MiniLM kept at ≥70% · accuracy of kept",
                  "DeBERTa ECE (T=1 → fitted)", "DeBERTa kept at ≥70% · accuracy of kept",
                  "MiniLM previous fit T=0.307 (ECE · kept · accuracy of kept)"], rows)


def latency(data):
    if data is None:
        return "_Not measured yet._"
    rows = [[repo, f"{row['median_ms']:.1f}", f"{row['p90_ms']:.1f}", row["n"]]
            for repo, row in data["models"].items()]
    median = {repo: row["median_ms"] for repo, row in data["models"].items()}
    ratio = median["9mark9/finbert-deberta-large-sentiment"] / median["9mark9/finbert-minilm-sentiment"]
    return (table(["Model", "median ms per sentence", "p90 ms", "n calls"], rows)
            + f"\n\nHardware: {data['hardware']}. Median ratio (DeBERTa/MiniLM): {ratio:.1f}×.")


def bias(results):
    keys = ("negative_recall", "negative_precision", "accuracy", "macro_f1")
    rows = []
    for repo, model in results["models"].items():
        label = "MiniLM" if "minilm" in repo else "DeBERTa"
        for name, test in model["test"].items():
            before, after = test["before"], test["after"]
            row = [f"{label}, T={model['temperature']:g}, b={model['chosen_bias']:g}",
                   results["space_rescore"]["sets"][name]["display"],
                   f"{before['n']:,} / {before['negative_support']:,}"]
            diffs = []
            for key, scale, digits in zip(keys, (100, 100, 100, 1), (1, 1, 2, 3)):
                row.append(f"{before[key] * scale:.{digits}f} → {after[key] * scale:.{digits}f}")
                diff = test["diff_ci"][key]
                point, lo, hi = [v * scale for v in (diff["point"], *diff["ci"])]
                places = 1 if scale == 100 else 3
                diffs.append(f"{signed(point, places)} [{signed(lo, places)}, {signed(hi, places)}]")
            flips = test["flips"]["changed"]
            rows.append([*row, flips, " · ".join(diffs) if flips else "no prediction changed"])
    return table(["Model, T, chosen b", "Test set", "n / negatives", "Neg. recall %",
                  "Neg. precision %", "Accuracy %", "Macro-F1", "Flipped",
                  "Δ recall · Δ precision · Δ acc · Δ macro-F1"], rows)


def official():
    data = json.loads(OFFICIAL_PATH.read_text())
    rows = [[MODEL_NAMES[short], accuracy_ci(row), f"{row['macro_f1']:.3f}", f"{row['weighted_f1']:.3f}"]
            for short, row in data["models"].items()]
    labels = ", ".join(f"{label} {count}" for label, count in data["labels"].items())
    return (f"FLARE FiQA-SA test split, n={data['n']} ({labels}); labels are the split's own. "
            f"Every row is a sentence of the frozen FiQA set, so these numbers reuse its stored scores "
            f"(no new model run); it is a re-slice of that already scored set, not new held-out data. "
            f"The split's label differs from the FiQA set's label on {data['n'] - data['label_agreement']} rows.\n\n"
            + table(["Model", "Accuracy [95% CI]", "Macro-F1", "Weighted F1"], rows))


def blocks(results, timings=None):
    return dict(accuracy=accuracy(results), pairs=pairs(results), calibration=calibration(results),
                latency=latency(timings), bias=bias(results), notes=TRAINING_NOTES, runs=FRESH_RUNS,
                official=official())


def main():
    root = __file__.rsplit("/", 2)[0] if "/" in __file__.rsplit("/", 1)[0] else "."
    with open(root + "/eval/results.json") as file:
        results = json.load(file)
    try:
        with open(root + "/eval/latency.json") as file:
            timings = json.load(file)
    except FileNotFoundError:
        timings = None
    path = root + "/README.md"
    with open(path) as file:
        readme = file.read()
    for name, markdown in blocks(results, timings).items():
        begin, end = f"<!-- BEGIN {name} -->", f"<!-- END {name} -->"
        before, rest = readme.split(begin, 1)
        _, after = rest.split(end, 1)
        readme = before + begin + "\n" + markdown + "\n" + end + after
    with open(path, "w") as file:
        file.write(readme)


if __name__ == "__main__":
    main()
