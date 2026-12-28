"""Unit tests for the label-mapping / softmax / abstain core in app.py.

Most tests use hand-built logits, a fake tokenizer/model, or saved scores.
The optional integration test loads model weights and datasets. Run: `python3 -m pytest test_app.py`.
"""

import hashlib
import json
import os
from collections import Counter
from itertools import combinations
from math import comb
import re
from pathlib import Path

import numpy as np
import pytest
import torch

import app
from eval import render_readme, summarize


_ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}


def test_softmax_map_sums_to_one_and_reads_label_order():
    logits = torch.tensor([[2.0, 1.0, 0.0]])
    m = app._softmax_map(logits, _ID2LABEL, temperature=1.0)
    assert set(m) == {"negative", "neutral", "positive"}
    assert abs(sum(m.values()) - 1.0) < 1e-6
    # Highest logit -> highest probability, mapped to the right label name.
    assert max(m, key=m.get) == "negative"


def test_temperature_sharpens_confidence():
    logits = torch.tensor([[2.0, 1.0, 0.0]])
    hot = app._softmax_map(logits, _ID2LABEL, temperature=1.0)
    cold = app._softmax_map(logits, _ID2LABEL, temperature=0.39)
    # Lower temperature makes the top class more peaked.
    assert cold["negative"] > hot["negative"]


def test_decide_confident_label():
    probs = {"negative": 0.05, "neutral": 0.05, "positive": 0.90}
    out = app._decide(probs, n_content_tokens=8, calibrated=True)
    assert "positive" in out
    assert "Abstain" not in out
    assert "90%" in out


def test_decide_abstains_below_threshold():
    probs = {"negative": 0.34, "neutral": 0.33, "positive": 0.33}
    out = app._decide(probs, n_content_tokens=8, calibrated=True)
    assert "Abstain" in out
    # 0.34 < _OOD_MAX_PROB (0.40) -> flat-probabilities drift note.
    assert "out-of-distribution" in out


def test_decide_short_input_note():
    probs = {"negative": 0.05, "neutral": 0.05, "positive": 0.90}
    out = app._decide(probs, n_content_tokens=2, calibrated=True)
    assert "very short" in out


def test_decide_uncalibrated_note():
    probs = {"negative": 0.05, "neutral": 0.05, "positive": 0.90}
    out = app._decide(probs, n_content_tokens=8, calibrated=False)
    assert "uncalibrated" in out


class _FakeEncoded(dict):
    def __init__(self):
        super().__init__(attention_mask=torch.ones(1, 6))


class _FakeTok:
    def __call__(self, text, **kw):
        return _FakeEncoded()


class _FakeOut:
    logits = torch.tensor([[0.1, 0.2, 3.0]])


class _FakeModel:
    def __call__(self, **kw):
        return _FakeOut()


def test_classify_one_end_to_end():
    prob_map, decision = app._classify_one(
        "Revenue jumped on strong demand",
        _FakeTok(), _FakeModel(), _ID2LABEL, temperature=1.0, calibrated=True,
    )
    assert max(prob_map, key=prob_map.get) == "positive"
    assert "positive" in decision


def test_classify_one_empty_input():
    prob_map, decision = app._classify_one(
        "   ", _FakeTok(), _FakeModel(), _ID2LABEL, temperature=1.0, calibrated=True
    )
    assert prob_map is None
    assert decision == "_Enter some financial text to classify._"


def test_classify_batch_skips_blank_lines(monkeypatch):
    # Patch the loader so no real weights are fetched.
    monkeypatch.setitem(app._LOADED, app._MODELS[app._DEFAULT_MODEL]["repo"],
                        (_FakeTok(), _FakeModel(), _ID2LABEL))
    out = app.classify_batch(app._DEFAULT_MODEL, "first line\n\n  \nsecond line")
    assert "| 1 |" in out and "| 2 |" in out
    assert "| 3 |" not in out


def test_classify_batch_abstain_row_never_shows_threshold_confidence(monkeypatch):
    # Top-class probability 0.696 is below the 70% threshold: the row must abstain and
    # must not print a rounded "70%" next to it (the single-input path truncates for this).
    monkeypatch.setattr(_FakeOut, "logits", torch.tensor([[0.0, 0.0, 1.5217]]))
    cfg = app._MODELS[app._DEFAULT_MODEL]
    monkeypatch.setitem(cfg, "temperature", 1.0)
    monkeypatch.setitem(app._LOADED, cfg["repo"], (_FakeTok(), _FakeModel(), _ID2LABEL))
    out = app.classify_batch(app._DEFAULT_MODEL, "some headline")
    row = next(ln for ln in out.splitlines() if ln.startswith("| 1 |"))
    assert "abstain" in row
    assert "70%" not in row
    assert "69.6%" in row


_EVAL_DIR = Path(__file__).resolve().parent / "eval"
_TEST_SETS = ("test_pb", "test_tw", "test_jb", "test_sf")


def _saved_scores(short):
    return json.loads((_EVAL_DIR / "scores" / f"{short}.json").read_text())


def _available_scores():
    for short in render_readme.MODEL_NAMES:
        for group, directory in (("tuned", "scores"), ("fresh", "scores/fresh")):
            path = _EVAL_DIR / directory / f"{short}.json"
            if path.exists():
                yield short, group, json.loads(path.read_text())


def test_metrics_table_matches_saved_scores():
    labels = ["negative", "neutral", "positive"]
    for short, group, data in _available_scores():
        repo = data["model"]
        to_canonical = np.array([labels.index(data["id2label"][str(i)].lower())
                                 for i in range(3)])
        for name in _TEST_SETS if group == "tuned" else summarize.FRESH:
            rows = data["sets"][name]
            gold = np.array([labels.index(label) for label in rows["gold"]])
            pred = to_canonical[np.asarray(rows["logits"]).argmax(axis=1)]
            accuracy = (gold == pred).mean()
            f1 = []
            for i in range(3):
                support = (gold == i).sum() + (pred == i).sum()
                tp = ((gold == i) & (pred == i)).sum()
                f1.append(2 * tp / support if support else 0.0)
            macro_f1 = np.mean(f1)
            saved = app._RESULTS["models"][repo]["sets"][name]
            assert saved["accuracy"] == pytest.approx(accuracy)
            assert saved["macro_f1"] == pytest.approx(macro_f1)

            display = app._RESULTS["sets"][name]["display"]
            column = list(render_readme.MODEL_NAMES).index(short) + 1
            for choice, cfg in app._MODELS.items():
                chosen_row, all_row = [line for line in app._metrics_md(choice).splitlines()
                                       if line.startswith(f"| {display} |")][:2]
                assert all_row.strip("|").split("|")[column].strip() == f"{accuracy:.2%} · {macro_f1:.3f}"
                if cfg["repo"] == repo:
                    assert f"| {accuracy:.2%} [" in chosen_row
                    assert f"| {macro_f1:.3f} [" in chosen_row


def test_exact_mcnemar():
    assert summarize._mcnemar_p(8, 3) == pytest.approx(0.2266, abs=1e-3)
    assert summarize._mcnemar_p(0, 0) == 1.0


def test_pairs_and_score_alignment():
    by_set = {}
    for short, group, data in _available_scores():
        for name in _TEST_SETS if group == "tuned" else summarize.FRESH:
            rows = data["sets"][name]
            pred = [data["id2label"][str(i)].lower()
                    for i in np.asarray(rows["logits"]).argmax(axis=1)]
            by_set.setdefault(name, {})[short] = (rows, np.asarray(pred) == rows["gold"])

    pairs = {(p["set"], p["a"], p["b"]): p for p in app._RESULTS["pairs"]}
    assert len(pairs) == len(app._RESULTS["pairs"])
    for name, scores in by_set.items():
        for a, b in combinations(scores, 2):
            rows_a, right_a = scores[a]
            rows_b, right_b = scores[b]
            assert rows_a["text_sha1"] == rows_b["text_sha1"]
            assert rows_a["gold"] == rows_b["gold"]
            saved = pairs.pop((name, a, b))
            a_only = int((right_a & ~right_b).sum())
            b_only = int((right_b & ~right_a).sum())
            total = a_only + b_only
            p = min(1.0, 2 * sum(comb(total, i) for i in range(min(a_only, b_only) + 1)) / 2**total)
            assert (saved["a_only"], saved["b_only"], saved["n"]) == (a_only, b_only, len(right_a))
            assert saved["mcnemar_p"] == pytest.approx(p)
            assert saved["acc_diff"] == pytest.approx(right_a.mean() - right_b.mean())
    assert not pairs

    ordered = sorted(app._RESULTS["pairs"], key=lambda pair: pair["mcnemar_p"])
    running = 0.0
    for j, pair in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - j) * pair["mcnemar_p"]))
        assert pair["mcnemar_p_holm"] == pytest.approx(running)


def test_significance_claims():
    pairs = {(p["set"], p["a"], p["b"]): p for p in app._RESULTS["pairs"]}
    significant = {key for key, p in pairs.items() if p["mcnemar_p_holm"] < 0.05}
    app_models = {"minilm", "deberta"}
    assert all(name != "fresh_semeval" or not app_models.intersection((a, b))
               for name, a, b in significant)
    for short, expected in (("minilm", 0.307), ("deberta", 0.598)):
        pair = pairs["fresh_semeval", short, "prosusai_finbert"]
        assert pair["mcnemar_p_holm"] == pytest.approx(expected, abs=0.005)

    head_to_head = {name for name, a, b in significant if (a, b) == ("minilm", "deberta")}
    assert head_to_head.intersection(_TEST_SETS) == {"test_tw"}
    assert head_to_head == {"test_tw", "fresh_fiqa", "fresh_nosible"}
    models = {model["short"]: model["sets"] for model in app._RESULTS["models"].values()}
    for name in app._RESULTS["sets"]:
        assert models["deberta"][name]["accuracy"] > models["minilm"][name]["accuracy"]

    baselines = ("prosusai_finbert", "finbert_tone", "distilroberta_fin")
    for short in app_models:
        for baseline in baselines:
            key = ("fresh_fiqa", short, baseline)
            assert key in significant
            assert pairs[key]["acc_diff"] > 0
    for baseline in baselines:
        key = ("fresh_nosible", "deberta", baseline)
        assert key in significant
        assert pairs[key]["acc_diff"] > 0
    for baseline in baselines[:2]:
        key = ("fresh_nosible", "minilm", baseline)
        assert key in significant
        assert pairs[key]["acc_diff"] > 0
    assert ("fresh_nosible", "minilm", "distilroberta_fin") not in significant

    readme = (_EVAL_DIR.parent / "README.md").read_text()
    assert "not significant after Holm" in readme
    assert not re.search(r"significantly\s+\*\*worse\*\*", readme)


def test_missing_files_and_frozen_rows():
    present = {(short, group) for short, group, _ in _available_scores()}
    missing = sorted(f"{short}:{group}" for short in render_readme.MODEL_NAMES
                     for group in ("tuned", "fresh") if (short, group) not in present)
    assert app._RESULTS["missing"] == missing
    for name in summarize.FRESH:
        manifest = (_EVAL_DIR.parent / "frozen" / f"{name}.sha256.txt").read_text()
        assert re.search(r"^sha256: [a-f0-9]{64}$", manifest, re.MULTILINE)
        count = int(re.search(r"^rows: (\d+)$", manifest, re.MULTILINE)[1])
        for _, group, data in _available_scores():
            if group == "fresh":
                rows = data["sets"][name]
                assert len(rows["text_sha1"]) == len(rows["gold"]) == len(rows["logits"]) == count


def test_frozen_manifest_label_counts():
    for name in summarize.FRESH:
        manifest = (_EVAL_DIR.parent / "frozen" / f"{name}.sha256.txt").read_text()
        counts = re.search(r"^labels: (.+)$", manifest, re.MULTILINE)[1]
        expected = {label: int(count) for label, count in
                    (entry.split() for entry in counts.split(", "))}
        for path in (_EVAL_DIR / "scores" / "fresh").glob("*.json"):
            rows = json.loads(path.read_text())["sets"][name]
            assert Counter(rows["gold"]) == expected, path


@pytest.mark.skipif(os.environ.get("FRESH_REBUILD") != "1", reason="requires pinned dataset downloads")
def test_frozen_sets_rebuild_from_pinned_sources(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    monkeypatch.syspath_prepend(str(_EVAL_DIR))
    import fresh_sets
    from neg_bias_eval import text_id

    fresh_sets.build(tmp_path, emit=print)
    for name in fresh_sets.FRESH:
        body = (tmp_path / f"{name}.jsonl").read_bytes()
        manifest = (_EVAL_DIR.parent / "frozen" / f"{name}.sha256.txt").read_text()
        assert hashlib.sha256(body).hexdigest() == fresh_sets.expected_sha(name)
        assert len(body) == int(re.search(r"^bytes: (\d+)$", manifest, re.MULTILINE)[1])

    sets = fresh_sets.load(tmp_path)
    for path in (_EVAL_DIR / "scores" / "fresh").glob("*.json"):
        scores = json.loads(path.read_text())["sets"]
        for name, (texts, labels) in sets.items():
            assert scores[name]["text_sha1"] == [text_id(text) for text in texts], path
            assert scores[name]["gold"] == labels, path


def test_minilm_temperature_refit():
    data = _saved_scores("minilm")
    rows = [summarize._score_arrays(data, name) for name in summarize.VAL]
    gold = np.concatenate([row[0] for row in rows])
    logits = np.concatenate([row[1] for row in rows])
    fit = summarize._fit_temperature(gold, logits, rows[0][2])
    assert app._MODELS[app._DEFAULT_MODEL]["temperature"] == fit
    assert fit != 0.307


def test_readme_matches_rendered_blocks():
    results = json.loads((_EVAL_DIR / "results.json").read_text())
    timing_path = _EVAL_DIR / "latency.json"
    timings = json.loads(timing_path.read_text()) if timing_path.exists() else None
    readme = (_EVAL_DIR.parent / "README.md").read_text()
    for name, expected in render_readme.blocks(results, timings).items():
        actual = readme.split(f"<!-- BEGIN {name} -->\n", 1)[1].split(f"\n<!-- END {name} -->", 1)[0]
        assert actual == expected


def test_no_negative_zero():
    results = json.loads((_EVAL_DIR / "results.json").read_text())
    timing_path = _EVAL_DIR / "latency.json"
    timings = json.loads(timing_path.read_text()) if timing_path.exists() else None
    blocks = render_readme.blocks(results, timings)
    for markdown in [*blocks.values(), *(app._metrics_md(choice) for choice in app._MODELS)]:
        assert not re.search(r"-0\.0+(?!\d)", markdown)
        assert "-0%" not in markdown


def test_fresh_runs_stated():
    assert render_readme.FRESH_RUNS in (_EVAL_DIR.parent / "README.md").read_text()
    for choice in app._MODELS:
        metrics = app._metrics_md(choice)
        assert render_readme.FRESH_RUNS in metrics
        assert "scored once." not in metrics.replace(render_readme.FRESH_RUNS, "", 1)


def test_bias_uses_app_temperatures():
    models = json.loads((_EVAL_DIR / "results.json").read_text())["models"]
    for cfg in app._MODELS.values():
        assert models[cfg["repo"]]["temperature"] == cfg["temperature"]


def test_batch_inference_error(monkeypatch):
    class BrokenModel:
        def __call__(self, **kw):
            raise RuntimeError("test inference failure")

    monkeypatch.setattr(app, "_load", lambda choice: (_FakeTok(), BrokenModel(), _ID2LABEL))
    out = app.classify_batch(app._DEFAULT_MODEL, "Revenue rose")
    assert "| error | — |" in out
    assert "abstain" not in out


def test_empty_batch_skips_load(monkeypatch):
    def fail(choice):
        raise AssertionError("unexpected model load")

    monkeypatch.setattr(app, "_load", fail)
    assert app.classify_batch(app._DEFAULT_MODEL, " \n") == "_No input. Enter one headline per line._"


def test_invalid_model_choice():
    message = ("Unknown model 'X'. Choose one of: MiniLM 33M (fast), "
               "DeBERTa-large 435M (accurate).")
    assert app.classify("X", "Revenue rose") == (None, message)
    assert app.classify_batch("X", "Revenue rose") == message
    assert app._metrics_md("X") == message


def test_single_decision_shows_timing(monkeypatch):
    monkeypatch.setattr(app, "_load", lambda choice: (_FakeTok(), _FakeModel(), _ID2LABEL))
    _, decision = app.classify(app._DEFAULT_MODEL, "Revenue rose")
    assert " ms on this Space's CPU" in decision


def test_metrics_uses_current_status():
    for choice in app._MODELS:
        metrics = app._metrics_md(choice)
        assert "~19x" not in metrics
        assert "separate validation slices" not in metrics


def test_results_reproduce():
    saved = json.loads((_EVAL_DIR / "results.json").read_text())

    # Point values must match exactly. Bootstrap CIs may move in the last digit
    # across numpy releases (multinomial sampler changes), so allow 0.005.
    def same(a, b, key=""):
        if isinstance(a, dict):
            assert a.keys() == b.keys(), key
            for k in a:
                same(a[k], b[k], k)
        elif isinstance(a, list):
            assert len(a) == len(b), key
            for x, y in zip(a, b):
                same(x, y, key)
        elif isinstance(a, float):
            assert abs(a - b) <= (5e-3 if key.endswith("_ci") else 1e-12), key
        else:
            assert a == b, key

    same(summarize.summarize(_EVAL_DIR / "scores"), saved["space_rescore"])


def test_app_temperature_from_results():
    for cfg in app._MODELS.values():
        assert cfg["temperature"] == app._RESULTS["models"][cfg["repo"]]["temperature"]


def test_blank_input_message():
    assert app.classify(app._DEFAULT_MODEL, " \t\n") == (
        None, "_Enter some financial text to classify._"
    )


def test_non_text_abstains():
    _, decision = app._classify_one(
        "x" * 4000, _FakeTok(), _FakeModel(), _ID2LABEL, temperature=1.0, calibrated=True
    )
    assert "Abstain" in decision
    assert "out-of-distribution" in decision


def test_non_text_hides_confidence(monkeypatch):
    prob_map, decision = app._classify_one(
        "x" * 4000, _FakeTok(), _FakeModel(), _ID2LABEL, temperature=1.0, calibrated=True
    )
    assert prob_map is None
    assert "%" not in decision
    assert "Top class" not in decision

    monkeypatch.setattr(app, "_load", lambda choice: (_FakeTok(), _FakeModel(), _ID2LABEL))
    assert "| abstain (not text) | — |" in app.classify_batch(app._DEFAULT_MODEL, "x" * 200)


def test_warm_up_runs_both_models(monkeypatch):
    calls = []
    monkeypatch.setattr(app, "classify", lambda choice, text: calls.append((choice, text)))
    app._warm_up()
    assert calls == [(choice, "Quarterly revenue rose on strong demand") for choice in app._MODELS]


def test_long_input_note():
    def long_tokenizer(text, **kw):
        return {"attention_mask": torch.ones(1, 150)}

    _, decision = app._classify_one(
        "Revenue jumped on strong demand",
        long_tokenizer, _FakeModel(), _ID2LABEL, temperature=1.0, calibrated=True,
    )
    assert "96-token" in decision


def test_pct_caps_display():
    assert app._pct(0.999) == ">99%"


def test_real_models_match_published_scores(monkeypatch):
    pytest.importorskip("transformers")
    pytest.importorskip("sklearn")
    pytest.importorskip("pyarrow")
    monkeypatch.syspath_prepend(str(_EVAL_DIR))
    from neg_bias_eval import load_sets, text_id

    sets = load_sets(print)
    for choice, cfg in app._MODELS.items():
        scores = _saved_scores(app._RESULTS["models"][cfg["repo"]]["short"])
        tok, mdl, _ = app._load(choice)
        for name in ("test_pb", "test_tw"):
            rows = scores["sets"][name]
            for i, text in enumerate(sets[name][0][:4]):
                assert text_id(text) == rows["text_sha1"][i]
                encoded = tok(text, truncation=True, max_length=256, padding=True,
                              return_tensors="pt")
                with torch.no_grad():
                    logits = mdl(**encoded).logits.cpu().tolist()[0]
                np.testing.assert_allclose(logits, rows["logits"][i], atol=2e-3, rtol=0)
                stored_label = scores["id2label"][str(np.argmax(rows["logits"][i]))].lower()
                probs, _ = app.classify(choice, text)
                assert max(probs, key=probs.get) == stored_label


def test_official_split_report_reproduces_and_is_frozen():
    from eval import official

    assert official.report() == json.loads((_EVAL_DIR / "official_fiqasa.json").read_text())
    manifest = (_EVAL_DIR.parent / "frozen" / "official_fiqasa.sha256.txt").read_text()
    data = (_EVAL_DIR / "official_fiqasa_test.json").read_bytes()
    assert f"sha256: {hashlib.sha256(data).hexdigest()}" in manifest
    assert f"bytes: {len(data)}" in manifest
    # The scoring code was hashed before the numbers were first computed.
    # Lint-only edits after the freeze are recorded with their new hashes in a dated note.
    note = (_EVAL_DIR.parent / "frozen" / "2026-11-29_lint_edits_note.txt").read_text()
    edited = {path: digest for digest, path in re.findall(r"^([0-9a-f]{64})  (\S+)$", note, flags=re.M)}
    for name in ("official.py", "neg_bias_eval.py"):
        digest = hashlib.sha256((_EVAL_DIR / name).read_bytes()).hexdigest()
        assert digest in manifest or digest == edited.get(f"eval/{name}"), name
    rows = json.loads(data)["rows"]
    fresh = json.loads((_EVAL_DIR / "scores" / "fresh" / "minilm.json").read_text())["sets"]["fresh_fiqa"]
    assert len(rows) == 235 and all(0 <= r["fresh_index"] < len(fresh["gold"]) for r in rows)
