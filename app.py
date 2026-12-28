"""
Financial Sentiment — FinBERT (MiniLM 33M vs DeBERTa-large 435M).

Two fine-tunes of the same v3 data mix (Financial PhraseBank, finance tweets,
press-release headlines), picked from one dropdown so the small-vs-large
accuracy/latency trade-off is visible:

  * 9mark9/finbert-minilm-sentiment   — MiniLM-L12, 33.4M params, fast on CPU.
  * 9mark9/finbert-deberta-large-sentiment — DeBERTa-v3-large, 435M params.

Both classify financial text as positive / negative / neutral via softmax over
config.id2label.
Both models are loaded and warmed on CPU in a background thread at startup.
Requests that arrive during loading wait for the model.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from eval.render_readme import (FRESH_RUNS, MODEL_NAMES, TRAINING_NOTES, accuracy_ci,
                                holm_text, kept, missing_note, official, p_text, paired_interval,
                                table)

if TYPE_CHECKING:
    import torch

# --- Shared decision knobs ---
_MAX_TOKENS = 256
_MAX_CHARS = 4000  # hard input cap to keep latency bounded and block abuse
_MAX_BATCH_CHARS = 40_000  # total paste cap for the Batch tab (the 100-row cap bounds model work)
# Below this top-class probability the UI abstains instead of forcing a label.
# See eval/results.json for per-set coverage at this threshold.
_ABSTAIN_THRESHOLD = 0.70
# Drift heuristics — flag inputs the model is poorly placed to judge.
_MIN_CONTENT_TOKENS = 4  # very short / low-context input
_OOD_MAX_PROB = 0.40  # flat probabilities across all classes -> possible OOD

# --- Model registry ---------------------------------------------------------
_EVAL_DIR = Path(__file__).parent / "eval"
_RESULTS = json.loads((_EVAL_DIR / "results.json").read_text())["space_rescore"]
_LATENCY_PATH = _EVAL_DIR / "latency.json"
_LATENCY = json.loads(_LATENCY_PATH.read_text()) if _LATENCY_PATH.exists() else None
# Both temperatures are fitted by NLL on validation slices only.
_MODELS: dict[str, dict] = {
    "MiniLM 33M (fast)": {
        "repo": "9mark9/finbert-minilm-sentiment",
        "params": "33.4M",
        "revision": "b17b64a7e54c3c9603f037003f2f42c97d146b82",
    },
    "DeBERTa-large 435M (accurate)": {
        "repo": "9mark9/finbert-deberta-large-sentiment",
        "params": "435M",
        "revision": "72631d9f83bf00c114c7db44399e6648578538e9",
    },
}
for _cfg in _MODELS.values():
    _rescore = _RESULTS["models"][_cfg["repo"]]
    _cfg.update(temperature=_rescore["temperature"], calibrated=_rescore["calibrated"])

_DEFAULT_MODEL = "MiniLM 33M (fast)"

# Startup warms both models in the background. The lock makes early requests wait
# for an in-progress load so they share one copy of the model.
_LOADED: dict[str, tuple] = {}
_LOAD_LOCK = threading.Lock()


def _load(choice: str) -> tuple:
    """Load (and cache) the tokenizer, model and lower-cased id2label map for a
    registry choice. Label order is read from the model config, never hard-coded
    — it varies by model."""
    cfg = _MODELS[choice]
    repo, revision = cfg["repo"], cfg["revision"]
    if repo in _LOADED:
        return _LOADED[repo]
    with _LOAD_LOCK:
        if repo not in _LOADED:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            try:
                tok = AutoTokenizer.from_pretrained(repo, revision=revision)
                mdl = AutoModelForSequenceClassification.from_pretrained(repo, revision=revision)
            except Exception as exc:  # network / HF outage / bad revision — give a clean message
                import gradio as gr
                raise gr.Error(f"Could not load model '{repo}' — the download failed. Try again shortly.") from exc
            mdl.eval()
            id2label = {i: mdl.config.id2label[i].lower() for i in mdl.config.id2label}
            _LOADED[repo] = (tok, mdl, id2label)
        return _LOADED[repo]


_EMPTY_INPUT = "_Enter some financial text to classify._"
_NON_TEXT_ABSTAIN = "**Abstain — not ordinary text.**"


def _pct(p):
    if p < _ABSTAIN_THRESHOLD:
        # Truncate, not round, so a probability just under 70% never prints as "70%, below 70%".
        return f"{int(p * 1000) / 10:.1f}%"
    return ">99%" if p >= 0.995 else f"{p:.0%}"


def _input_notes(text: str, n_content_tokens: int) -> tuple[bool, list[str]]:
    words = text.split()
    chars = "".join(words)
    # Digits count as text: numeric finance lines ("10-year yield at 1.812%") must pass.
    # URLs are common and in-domain in finance tweets/headlines, so a long URL token must
    # not trip the long-token guard (which previously abstained on any word > 30 chars);
    # the "flags no test row / 1 validation row" figure predates this URL exception.
    non_url_words = [w for w in words if not w.lower().startswith(("http://", "https://", "www."))]
    non_text = (
        sum(c.isalnum() for c in chars) * 2 < len(chars)
        or any(len(word) > 30 for word in non_url_words)
        or (len(words) >= 8 and len(set(words)) * 5 < len(words))
    )
    notes = []
    if non_text:
        notes.append("does not look like ordinary sentence text — out-of-distribution")
    if n_content_tokens > 96:
        notes.append("longer than the 96-token training length — out-of-distribution, "
                     "label may not reflect the whole text")
    if len(text) > _MAX_CHARS:
        notes.append("truncated to 4,000 characters")
    return non_text, notes


def _decide(
    prob_map: dict[str, float], n_content_tokens: int, calibrated: bool,
    non_text: bool = False, input_notes: list[str] | None = None,
) -> str:
    """Human-readable verdict: a confident label, or an explicit abstain, plus
    any input-drift note. Confidence is the top-class probability (calibrated
    only when the chosen model has a fitted temperature)."""
    label = max(prob_map, key=prob_map.get)
    prob = prob_map[label]

    notes = []
    # Non-text strings collapse to a few unknown tokens; "short" would mislead there.
    if n_content_tokens < _MIN_CONTENT_TOKENS and not non_text:
        notes.append("very short / low-context input")
    if prob < _OOD_MAX_PROB:
        notes.append("flat probabilities — possible out-of-distribution input")
    if not calibrated:
        notes.append("confidence uncalibrated for this model")
    notes.extend(input_notes or [])
    drift = f"  \n_Note: {'; '.join(notes)}._" if notes else ""

    if non_text:
        return f"{_NON_TEXT_ABSTAIN} No label or confidence is shown for this input." + drift
    if prob < _ABSTAIN_THRESHOLD:
        return (
            f"**Abstain — low confidence.** Top class *{label}* at {_pct(prob)}, "
            f"below the {_ABSTAIN_THRESHOLD:.0%} confidence threshold." + drift
        )
    return f"**{label}** · confidence {_pct(prob)}" + drift


def _softmax_map(
    logits: torch.Tensor, id2label: dict[int, str], temperature: float
) -> dict[str, float]:
    """Temperature-scaled softmax over logits, keyed by label name."""
    import torch

    probs = torch.softmax(logits / temperature, dim=-1)[0]
    return {id2label[i]: float(probs[i]) for i in range(len(id2label))}


def _classify_one(text: str, tok, mdl, id2label, temperature, calibrated, *, choice=None):
    """Run one input through a loaded model. Returns (prob_map, decision).
    Validated and length-capped; any failure degrades gracefully."""
    if not isinstance(text, str) or not text.strip():
        return None, _EMPTY_INPUT
    text = text.strip()
    try:
        import torch

        start = time.perf_counter()
        encoded = tok(text[:_MAX_CHARS], return_tensors="pt",
                      truncation=True, max_length=_MAX_TOKENS)
        with torch.no_grad():
            logits = mdl(**encoded).logits
            prob_map = _softmax_map(logits, id2label, temperature)
        elapsed_ms = (time.perf_counter() - start) * 1000
        # Content tokens exclude the two special tokens ([CLS], [SEP]).
        n_content = int(encoded["attention_mask"].sum()) - 2
        non_text, notes = _input_notes(text, n_content)
        decision = _decide(prob_map, n_content, calibrated, non_text, notes)
        if choice is not None:
            decision += f"\n\n_{choice} · {elapsed_ms:.1f} ms on this Space's CPU_"
        return (None if non_text else prob_map), decision
    except Exception as exc:  # never leak a stack trace to the UI
        print(f"[classify] inference error: {exc}")
        return None, "**Inference error** — the model failed on this input, so nothing was classified."


def _unknown_model(choice):
    return f"Unknown model '{choice}'. Choose one of: {', '.join(_MODELS)}."


def classify(choice: str, text: str) -> tuple[dict[str, float] | None, str]:
    """Single-input entry point: returns ({label: probability}, decision md)."""
    if choice not in _MODELS:
        return None, _unknown_model(choice)
    if not isinstance(text, str) or not text.strip():
        return None, _EMPTY_INPUT
    cfg = _MODELS[choice]
    tok, mdl, id2label = _load(choice)
    return _classify_one(text, tok, mdl, id2label, cfg["temperature"], cfg["calibrated"], choice=choice)


def _warm_up():
    for choice in _MODELS:
        start = time.perf_counter()
        try:
            classify(choice, "Quarterly revenue rose on strong demand")
            print(f"[warm-up] {choice} · {(time.perf_counter() - start) * 1000:.1f} ms")
        except Exception as exc:
            print(f"[warm-up] {choice} · {exc}")


def classify_batch(choice: str, text: str) -> str:
    """One headline per line -> a markdown table of per-row label + confidence,
    keeping the calibrated abstain. Blank lines are skipped."""
    if choice not in _MODELS:
        return _unknown_model(choice)
    if text and len(text) > _MAX_BATCH_CHARS:
        return f"_Batch input too large (over {_MAX_BATCH_CHARS:,} characters). Trim it and try again._"
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return "_No input. Enter one headline per line._"

    cfg = _MODELS[choice]
    tok, mdl, id2label = _load(choice)
    start = time.perf_counter()
    rows = ["| # | Input | Label | Confidence |", "|---|-------|-------|-----------|"]
    for i, line in enumerate(lines[:100], start=1):  # cap rows to bound latency
        prob_map, decision = _classify_one(
            line, tok, mdl, id2label, cfg["temperature"], cfg["calibrated"]
        )
        shown = (line[:80] + "…") if len(line) > 80 else line
        shown = shown.replace("|", "\\|")
        if decision.startswith(_NON_TEXT_ABSTAIN):
            rows.append(f"| {i} | {shown} | abstain (not text) | — |")
            continue
        if not prob_map:
            rows.append(f"| {i} | {shown} | error | — |")
            continue
        label = max(prob_map, key=prob_map.get)
        prob = prob_map[label]
        verdict = "abstain" if prob < _ABSTAIN_THRESHOLD else label
        rows.append(f"| {i} | {shown} | {verdict} | {_pct(prob)} |")
    note = "" if len(lines) <= 100 else "\n\n_Showing first 100 of %d lines._" % len(lines)
    elapsed_ms = (time.perf_counter() - start) * 1000
    n = min(100, len(lines))
    timing = f"\n\n_{n} rows in {elapsed_ms:.1f} ms ({elapsed_ms / n:.1f} ms per row)_"
    return "\n".join(rows) + timing + note


def _latency_text(repo):
    row = _LATENCY["models"].get(repo) if _LATENCY else None
    return f" · {row['median_ms']:.1f} ms median after warm-up on {_LATENCY['hardware']}" if row else ""


def _metrics_md(choice: str) -> str:
    if choice not in _MODELS:
        return _unknown_model(choice)
    cfg = _MODELS[choice]
    model = _RESULTS["models"][cfg["repo"]]
    by_short = {entry["short"]: entry["sets"] for entry in _RESULTS["models"].values()}
    sets = _RESULTS["sets"]
    status = "calibrated" if model["calibrated"] else "uncalibrated"
    sections = [
        f"**{choice}** · {cfg['params']} params{_latency_text(cfg['repo'])} · {status} "
        f"(T={model['temperature']:g}, {model['temperature_source']})",
        "The four older sets are **tuned**. Every candidate was scored on them and they "
        "decided releases. The three fresh sets were frozen by SHA-256 before any scoring.",
        FRESH_RUNS,
    ]
    if _RESULTS["missing"]:
        sections.append(missing_note(_RESULTS))
    chosen_rows, all_rows, paired_rows = [], [], []
    lookup = {(pair["set"], pair["a"], pair["b"]): pair for pair in _RESULTS["pairs"]}
    short = model["short"]
    for name, info in sets.items():
        display = info["display"]
        row = model["sets"].get(name)
        if row:
            lo, hi = row["macro_f1_ci"]
            cells = [row["n"], accuracy_ci(row),
                     f"{row['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}]", f"{row['ece']:.3f}", kept(row)]
        else:
            cells = ["not scored yet"] * 5
        chosen_rows.append([display, info["status"], *cells])
        scores = [by_short.get(key, {}).get(name) for key in MODEL_NAMES]
        all_rows.append([display, *(f"{r['accuracy']:.2%} · {r['macro_f1']:.3f}"
                                    if r else "not scored yet" for r in scores)])
        for other, label in MODEL_NAMES.items():
            if other == short:
                continue
            pair = lookup.get((name, short, other))
            sign = 1 if pair else -1
            pair = pair or lookup.get((name, other, short))
            if pair:
                counts = [pair["a_only"], pair["b_only"]][::sign]
                cells = [paired_interval(pair, sign), f"{counts[0]} · {counts[1]}",
                         p_text(pair["mcnemar_p"]), holm_text(pair["mcnemar_p_holm"])]
            else:
                cells = ["not scored yet"] * 4
            paired_rows.append([display, label, *cells])
    sections.extend([
        table(["Set", "Status", "n", "Accuracy [95% CI]", "Macro-F1 [95% CI]", "ECE",
               "Kept at ≥70% · accuracy of kept"], chosen_rows),
        "**All models, accuracy · macro-F1**",
        table(["Set", "MiniLM", "DeBERTa", *list(MODEL_NAMES.values())[2:]], all_rows),
        "<details><summary>Paired tests against the chosen model</summary>\n\n"
        + table(["Set", "Other model", "Accuracy difference, points [paired 95% CI]",
                 "Only chosen right · only other right", "Exact McNemar p (unadjusted)",
                 f"Holm-adjusted p ({len(_RESULTS['pairs'])} tests)"], paired_rows)
        + "\n\n</details>",
        TRAINING_NOTES,
        "**Official benchmark split**\n\n" + official(),
    ])
    if short == "minilm":
        sections.append("Previous temperature 0.307 was fitted on half of the tweet test file; "
                        f"it is replaced by T={model['temperature']:g} fitted on validation "
                        "slices only (old numbers in the README).")
    return "\n\n".join(sections)


_EXAMPLES = [
    "The company posted record quarterly profit, beating all analyst estimates",
    "Shares plunged after the firm warned of mounting losses and layoffs",
    "The board will meet on Thursday to review the quarterly report",
    "Net loss widened sharply as costs spiraled out of control",
]


_INTRO = f"""
# 📈 Financial Sentiment — FinBERT (small vs large)

Classify financial text as positive / negative / neutral, and compare a compact
model against a large one on the **same** data mix:

- [**MiniLM 33M**](https://huggingface.co/9mark9/finbert-minilm-sentiment){_latency_text(_MODELS[_DEFAULT_MODEL]["repo"])}.
- [**DeBERTa-large 435M**](https://huggingface.co/9mark9/finbert-deberta-large-sentiment) — higher accuracy than MiniLM on all seven sets, significantly after Holm correction on three (tweets, FiQA, NOSIBLE){_latency_text(_MODELS["DeBERTa-large 435M (accurate)"]["repo"])}.

Both models are loaded and warmed in a background thread at startup. Requests
that arrive during loading wait for the model.

The UI **abstains** below 70% top-class confidence, or when the input
does not look like ordinary text, rather than force a label. English only; labels
one sentence's tone — not price prediction, not investment advice.

⚠️ MiniLM keys on sentiment words, so it can mislabel **improvement-phrased declines**
("losses narrowed", "costs fell", "smaller drop than feared") as positive/negative by
the surface word rather than the direction — prefer **DeBERTa-large** when the phrasing
is directional.

*Built from the educational from-scratch project at
[github.com/shaikn6/nano-finbert](https://github.com/shaikn6/nano-finbert).*
"""


def build_demo():
    """Construct the Gradio Blocks UI. gradio is imported here so the module
    stays importable (for tests) without gradio installed."""
    import gradio as gr

    with gr.Blocks(
        title="Financial Sentiment — FinBERT small vs large", analytics_enabled=False
    ) as demo:
        gr.Markdown(_INTRO)
        model_choice = gr.Dropdown(
            choices=list(_MODELS), value=_DEFAULT_MODEL, label="Model", allow_custom_value=True
        )
        metrics = gr.Markdown(_metrics_md(_DEFAULT_MODEL))

        with gr.Tab("Single"):
            text_in = gr.Textbox(
                lines=3,
                max_length=_MAX_CHARS,
                label="Financial text",
                placeholder="e.g. Quarterly revenue jumped 24% on record cloud demand",
            )
            run_btn = gr.Button("Classify", variant="primary")
            probs_out = gr.Label(num_top_classes=3, label="Probabilities")
            decision_out = gr.Markdown(label="Decision")
            gr.Examples(examples=_EXAMPLES, inputs=text_in)
            run_btn.click(classify, [model_choice, text_in], [probs_out, decision_out])

        with gr.Tab("Batch"):
            batch_in = gr.Textbox(
                lines=8,
                max_length=_MAX_BATCH_CHARS,
                label="One headline per line",
                placeholder="Record profit beats estimates\nShares plunge on loss warning\nBoard meets Thursday to review report",
            )
            batch_btn = gr.Button("Classify all", variant="primary")
            batch_out = gr.Markdown(label="Results")
            batch_btn.click(classify_batch, [model_choice, batch_in], batch_out)

        model_choice.change(_metrics_md, model_choice, metrics)
    return demo


if __name__ == "__main__":
    threading.Thread(target=_warm_up, daemon=True).start()
    build_demo().launch()
