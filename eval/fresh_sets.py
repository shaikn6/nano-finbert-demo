"""Build and load the frozen evaluation sets that no model or rule here was tuned on.

Run once, before any model is scored on them: python fresh_sets.py build OUT_DIR
That prints each file's sha256; frozen/<name>.sha256.txt records it. load() refuses a
file whose sha256 differs, so every later score is on exactly the frozen rows.

Rules, fixed before any model saw these rows:
- FiQA 2018 task 1 (pauri32/fiqa-2018, all three splits pooled) and SemEval-2017 task 5
  headlines (ChanceFocus/flare-tsa) give a score in [-1, 1] per target. Label: score < -0.1
  negative, -0.1 <= score < 0.1 neutral, score >= 0.1 positive (the FinGPT benchmark's cut).
  A sentence is kept once, only when all its targets get the same label.
- NOSIBLE/financial-sentiment: machine-labelled news snippets of at most 60 words, 2,000
  drawn with random.Random(2026) after the exclusions below.
- Dropped everywhere: any text whose letters-and-digits key matches PhraseBank (all four
  agreement files), the tweet files, the Jean-Baptiste files, any SEntFiN split, the
  8,000-row NOSIBLE sample a rejected training run tried (seed 42), or an earlier fresh set.
"""
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from neg_bias_eval import LABELS, jb, phrasebank, sentfin, twitter

FIQA_REV = "74b7dd5d4fc61e0fa5d979bef2c53111ea69c58a"
TSA_REV = "05c15be15d4fbfb54018d443d345a82f9a42dd73"
NS_REV = "9bd8206a729ccd64fa259f0368f0b4025bb472af"
FRESH = ["fresh_fiqa", "fresh_semeval", "fresh_nosible"]
FROZEN_DIR = Path(__file__).resolve().parent.parent / "frozen"


def key(t):
    return re.sub(r"[^a-z0-9]", "", t.lower())


def score_label(x):
    return "negative" if x < -0.1 else "neutral" if x < 0.1 else "positive"


def _unanimous(rows, exclude, emit, name):
    """rows: (text, label) per target, in source order -> one row per sentence."""
    by, conflicts, dropped = {}, set(), 0
    for text, label in rows:
        k = key(text)
        if k in by and by[k][1] != label:
            conflicts.add(k)
        by.setdefault(k, (text.strip(), label))
    out = []
    for k, row in by.items():
        if k in conflicts:
            continue
        if k in exclude:
            dropped += 1
            continue
        out.append(row)
    emit(f"{name}: {len(rows)} target rows, {len(by)} sentences, {len(conflicts)} with mixed labels dropped, "
         f"{dropped} overlapping training/eval/earlier text dropped, {len(out)} kept")
    return out


def _exclusion(emit):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    sources = {f"phrasebank_{a}": phrasebank(a)[0] for a in ("AllAgree", "75Agree", "66Agree", "50Agree")}
    sources.update(tweets_train=twitter("train")[0], tweets_valid=twitter("valid")[0],
                   jb_train=jb("train")[0], jb_test=jb("test")[0])
    for split in ("train", "validation", "test"):
        sources[f"sentfin_{split}"] = sentfin(split)[0]
    t = pq.read_table(hf_hub_download("NOSIBLE/financial-sentiment", "data.parquet", repo_type="dataset",
                                      revision=NS_REV), columns=["text", "label"]).to_pylist()
    short = [r for r in t if len(r["text"].split()) <= 60 and r["label"] in LABELS]
    sources["nosible_seed42_8000"] = [r["text"] for r in random.Random(42).sample(short, 8000)]
    exclude = set()
    for name, texts in sources.items():
        emit(f"exclusion source {name}: {len(texts)} texts")
        exclude |= {key(x) for x in texts}
    return exclude, short


def build(out_dir, emit=print):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    exclude, nosible_short = _exclusion(emit)
    sets = {}
    rows = []
    for split in ("train", "validation", "test"):
        path = hf_hub_download("pauri32/fiqa-2018", f"{split}.csv", repo_type="dataset", revision=FIQA_REV)
        rows += [(r["sentence"], score_label(float(r["sentiment_score"])))
                 for r in csv.DictReader(open(path, newline="", encoding="utf-8"))]
    sets["fresh_fiqa"] = _unanimous(rows, exclude, emit, "fresh_fiqa")
    exclude |= {key(t) for t, _ in sets["fresh_fiqa"]}

    path = hf_hub_download("ChanceFocus/flare-tsa", "data/test-00000-of-00001-d4b19a7ec5f104a2.parquet",
                           repo_type="dataset", revision=TSA_REV)
    rows = [(r["text"], score_label(float(r["answer"]))) for r in pq.read_table(path).to_pylist()]
    sets["fresh_semeval"] = _unanimous(rows, exclude, emit, "fresh_semeval")
    exclude |= {key(t) for t, _ in sets["fresh_semeval"]}

    seen, pool = set(), []
    for r in nosible_short:
        k = key(r["text"])
        if k not in exclude and k not in seen:
            seen.add(k)
            pool.append((r["text"].strip(), r["label"]))
    emit(f"fresh_nosible: {len(nosible_short)} short labelled snippets, {len(pool)} after exclusions and dedup")
    sets["fresh_nosible"] = random.Random(2026).sample(pool, 2000)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for name, data in sets.items():
        body = "".join(json.dumps({"text": t, "label": lab}, ensure_ascii=False, sort_keys=True) + "\n"
                       for t, lab in data).encode("utf-8")
        (Path(out_dir) / f"{name}.jsonl").write_bytes(body)
        counts = {lab: sum(x == lab for _, x in data) for lab in LABELS}
        emit(f"FROZEN {name} n={len(data)} bytes={len(body)} sha256={hashlib.sha256(body).hexdigest()} labels={counts}")
    return sets


def expected_sha(name):
    for line in (FROZEN_DIR / f"{name}.sha256.txt").read_text().splitlines():
        if line.startswith("sha256:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sha256 line for {name}")


def load(data_dir):
    """{name: (texts, labels)} for every frozen set; raises if a file is not the frozen one."""
    out = {}
    for name in FRESH:
        body = (Path(data_dir) / f"{name}.jsonl").read_bytes()
        got = hashlib.sha256(body).hexdigest()
        if got != expected_sha(name):
            raise ValueError(f"{name}: sha256 {got} is not the frozen {expected_sha(name)}")
        rows = [json.loads(line) for line in body.decode("utf-8").splitlines()]
        out[name] = [r["text"] for r in rows], [r["label"] for r in rows]
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "build":
        sys.exit("usage: python fresh_sets.py build OUT_DIR")
    build(sys.argv[2])
