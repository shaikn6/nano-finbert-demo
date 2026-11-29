"""Tune a negative logit bias on validation and evaluate it on the four tuned test sets.
Run: python neg_bias_eval.py score --model REPO --temperature 1 --out scores.json [--fresh DIR]
     python neg_bias_eval.py analyze --scores scores.json --out results.json
The four test sets are never used for choosing the bias (they are tuned data for other choices).
"""
import argparse
import csv
import hashlib
import json
import platform
import zipfile
from pathlib import Path
import numpy as np

# torch, pyarrow and sklearn are imported inside the functions that need them, so
# summarize.py and the tests can reuse the metric helpers with only numpy installed.

LABELS = ["negative", "neutral", "positive"]

TW_REV = "ccbe24de388e287beb92dd393a335c376b350ac3"

JB_REV = "547fa98342d2c80734a1c841dbf3de2cfcaaab95"

TW_MAP = {"0": "negative", "1": "positive", "2": "neutral"}  # Bearish, Bullish, Neutral

JB_MAP = {0: "negative", 1: "neutral", 2: "positive"}  # ClassLabel names in dataset_infos.json

PB_REV = "8d3fe0c36d5feec6b3cc5e455b0fcb4820fb9964"

SF_REV = "d6294b768091ae7198051294c7fdeee2fbfbd224"

# Model weights are read at these commits, so a later push to a model repo cannot change a score.
REVISIONS = {
    "9mark9/finbert-minilm-sentiment": "b17b64a7e54c3c9603f037003f2f42c97d146b82",
    "9mark9/finbert-deberta-large-sentiment": "72631d9f83bf00c114c7db44399e6648578538e9",
    "ProsusAI/finbert": "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031",
    "yiyanghkust/finbert-tone": "4921590d3c0c3832c0efea24c8381ce0bda7844b",
    "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis": "ae0eab9ad336d7d548e0efe394b07c04bcaf6e91",
}

# Publish hashes rather than dataset text (PhraseBank is CC BY-NC-SA).
# Reload the pinned dataset revisions and hash the rows to check alignment.
def text_id(t):
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:10]

def norm(t):
    return " ".join(t.lower().split())

def phrasebank(agree="AllAgree"):  # AllAgree, 75Agree, 66Agree or 50Agree
    from huggingface_hub import hf_hub_download

    z = zipfile.ZipFile(hf_hub_download("takala/financial_phrasebank", "data/FinancialPhraseBank-v1.0.zip", repo_type="dataset", revision=PB_REV))
    name = [x for x in z.namelist() if x.endswith(f"Sentences_{agree}.txt") and not x.startswith("__MACOSX")][0]
    rows = [lab.rsplit("@", 1) for lab in z.read(name).decode("latin-1").splitlines() if "@" in lab]
    return [t.strip() for t, _ in rows], [s.strip() for _, s in rows]

def phrasebank_split():
    """Stratified 70/15/15, random_state=42: test first, then validation from the rest."""
    from sklearn.model_selection import train_test_split

    X, y = phrasebank()
    Xtv, Xte, ytv, yte = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    Xtr, Xva, ytr, yva = train_test_split(Xtv, ytv, test_size=0.15 / 0.85, stratify=ytv, random_state=42)
    return (Xtr, ytr), (Xva, yva), (Xte, yte)

def twitter(split):  # "train" or "valid"
    from huggingface_hub import hf_hub_download

    p = hf_hub_download("zeroshot/twitter-financial-news-sentiment", f"sent_{split}.csv", repo_type="dataset", revision=TW_REV)
    rows = list(csv.DictReader(open(p, newline="", encoding="utf-8")))
    return [r["text"] for r in rows], [TW_MAP[r["label"]] for r in rows]

def jb(split):  # "train" or "test"; text = headline (title)
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    f = {"train": "data/train-00000-of-00001-f6c9e78174b9882e.parquet", "test": "data/test-00000-of-00001-f8c02546a74f96bb.parquet"}[split]
    rows = pq.read_table(hf_hub_download("Jean-Baptiste/financial_news_sentiment", f, repo_type="dataset", revision=JB_REV)).to_pylist()
    return [r["title"] for r in rows], [JB_MAP[int(r["labels"])] for r in rows]

def sentfin(split="test"):
    """SEntFiN headlines (tasksource/sentfin repackaging, 80/10/10 split grouped by headline). The source
    labels each entity in a headline; a headline is kept only when every entity has the same label."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rows = pq.read_table(hf_hub_download("tasksource/sentfin", f"data/{split}-00000-of-00001.parquet", repo_type="dataset", revision=SF_REV)).to_pylist()
    by = {}
    for r in rows:
        hid = json.loads(r["metadata"])["headline_id"]
        by.setdefault(hid, (r["sentence1"], set()))[1].add(r["labels"])
    keep = [(t, next(iter(ls))) for t, ls in by.values() if len(ls) == 1]
    return [t for t, _ in keep], [lab for _, lab in keep]

VAL = ['val_pb', 'val_tw', 'val_jb', 'val_sf']
TEST = ['test_pb', 'test_tw', 'test_jb', 'test_sf']
SELECTION = ('Grid b=0.00,0.05,...,8.00; feasible iff every validation slice has '
             'three-label macro-F1(b) >= macro-F1(0)-0.005. Choose the largest b '
             'such that every grid value in [0,b] is feasible. Validation only.')
SHIP = ('Adopt iff chosen_bias > 0, negative-recall difference CI lower bound > 0 '
        'on test_jb and test_sf, and macro-F1 point difference >= -0.01 on all four test sets.')


def load_sets(emit):
    from sklearn.model_selection import train_test_split

    _, pbv, pbt = phrasebank_split()
    sets = dict(zip(TEST, [pbt, twitter('valid'), jb('test'), sentfin('test')]))
    sets['val_pb'], sets['val_sf'] = pbv, sentfin('validation')
    for name, loader in [('val_tw', twitter), ('val_jb', jb)]:
        x, y = loader('train')
        _, xv, _, yv = train_test_split(x, y, test_size=0.10, stratify=y, random_state=42)
        sets[name] = xv, yv
    held = {norm(t) for name in TEST for t in sets[name][0]}
    for name in VAL:
        x, y = sets[name]
        keep = [(t, lab) for t, lab in zip(x, y) if norm(t) not in held]
        emit(f'{name}: dropped {len(x) - len(keep)} validation/test overlaps')
        sets[name] = [t for t, _ in keep], [lab for _, lab in keep]
    return sets


def score(model_repo, temperature, out_path, limit=None, progress=None, fresh_dir=None):
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    if not np.isfinite(temperature) or temperature <= 0 or (limit is not None and limit <= 0):
        raise ValueError('temperature and limit must be positive')
    def emit(message):
        print(message, flush=True)
        if progress is not None:
            progress(message)
    emit('loading datasets')
    if fresh_dir:  # the frozen sets; load() refuses any file whose sha256 is not the frozen one
        from fresh_sets import FRESH, load
        sets, names = load(fresh_dir), FRESH
    else:
        sets, names = load_sets(emit), VAL + TEST
    revision = REVISIONS[model_repo]
    emit(f'loading {model_repo}@{revision}')
    tok = AutoTokenizer.from_pretrained(model_repo, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(model_repo, revision=revision, torch_dtype=torch.float32)
    model = model.to('cpu').float().eval()
    labels = {int(k): v.lower() for k, v in model.config.id2label.items()}
    if sorted(labels) != [0, 1, 2] or set(labels.values()) != set(LABELS):
        raise ValueError(f'Expected three sentiment labels, got {labels}')
    result = dict(model=model_repo, revision=revision, temperature=temperature, id2label=labels, sets={},
                  max_length=256, versions=dict(python=platform.python_version(),
                  torch=torch.__version__, transformers=transformers.__version__))
    with torch.no_grad():
        for name in names:
            x, y = sets[name]
            x, y = x[:limit], y[:limit]
            logits = []
            for i in range(0, len(x), 32):
                enc = tok(x[i:i + 32], truncation=True, max_length=256, padding=True, return_tensors='pt')
                logits.extend(model(**enc).logits.cpu().tolist())
                emit(f'{name}: {len(logits)}/{len(x)} rows')
            result['sets'][name] = dict(text_sha1=[text_id(t) for t in x], gold=y,
                                        logits=[[round(v, 5) for v in row] for row in logits])
    Path(out_path).write_text(json.dumps(result, allow_nan=False))
    emit('done')


def matrix(gold, pred):
    return np.bincount(3 * gold + pred, minlength=9).reshape(3, 3)


def metrics(cm):
    tp = np.diag(cm).astype(float)
    def div(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)

    p, r = div(tp, cm.sum(0)), div(tp, cm.sum(1))
    f = div(2 * tp, cm.sum(0) + cm.sum(1))
    return np.array([tp.sum() / cm.sum() if cm.sum() else 0., f.mean(), r[0], p[0]]), p, r, f


KEYS = ['accuracy', 'macro_f1', 'negative_recall', 'negative_precision']


def predict(scaled, bias, neg):
    z = scaled.copy()
    z[:, neg] += bias
    exp = np.exp(z - z.max(axis=1, keepdims=True))
    prob = exp / exp.sum(axis=1, keepdims=True)
    return z.argmax(axis=1), prob.max(axis=1)


def report(gold, pred, confidence):
    cm = matrix(gold, pred)
    values, p, r, f = metrics(cm)
    kept = confidence >= .70
    correct = gold == pred
    bins = np.minimum((confidence * 15).astype(int), 14)
    ece = sum(np.mean(bins == b) * abs(correct[bins == b].mean() - confidence[bins == b].mean())
              for b in range(15) if np.any(bins == b))
    return dict(n=len(gold), negative_support=int(cm[0].sum()), **dict(zip(KEYS, values.tolist())),
                per_class={lab: dict(precision=float(p[i]), recall=float(r[i]), f1=float(f[i]),
                                   support=int(cm[i].sum())) for i, lab in enumerate(LABELS)},
                confusion_matrix=cm.tolist(), abstain_coverage=float(kept.mean()),
                abstain_accuracy=float(correct[kept].mean()) if kept.any() else None, ece=float(ece))


def bootstrap(gold, before, after):
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(2000):
        idx = rng.integers(0, len(gold), len(gold))
        diffs.append(metrics(matrix(gold[idx], after[idx]))[0] - metrics(matrix(gold[idx], before[idx]))[0])
    point = metrics(matrix(gold, after))[0] - metrics(matrix(gold, before))[0]
    ci = np.percentile(diffs, [2.5, 97.5], axis=0)
    return {k: dict(point=float(point[i]), ci=ci[:, i].tolist()) for i, k in enumerate(KEYS)}


def margins(values):
    return dict(n=len(values), quantiles=dict(zip(['25', '50', '75', '90'],
                np.percentile(values, [25, 50, 75, 90]).tolist() if len(values) else [None] * 4)))


def analyze(paths, out_path, temperatures=None):
    temperatures = temperatures or {}
    output = dict(rule_selection=SELECTION, rule_ship=SHIP, bootstrap=dict(n=2000, seed=0), models={})
    grid = (np.arange(161) / 20).tolist()
    for path in paths:
        data = json.loads(Path(path).read_text())
        temp = float(temperatures.get(data['model'], data['temperature']))
        labels = {int(k): v.lower() for k, v in data['id2label'].items()}
        if not np.isfinite(temp) or temp <= 0 or sorted(labels) != [0, 1, 2] or set(labels.values()) != set(LABELS):
            raise ValueError('Invalid temperature or id2label')
        neg = next(i for i, lab in labels.items() if lab == 'negative')
        to_canonical = np.array([LABELS.index(labels[i]) for i in range(3)])
        sets = {}
        for name in VAL + TEST:
            s = data['sets'][name]
            gold = np.array([LABELS.index(lab) for lab in s['gold']])
            z = np.asarray(s['logits'], dtype=float) / temp
            if len(gold) == 0 or z.shape != (len(gold), 3) or len(s.get("text", s.get("text_sha1", []))) != len(gold) or not np.isfinite(z).all():
                raise ValueError(f'{name}: expected nonempty, aligned rows with finite 3-column logits')
            sets[name] = gold, z
        val, diagnostics, pooled = {}, {}, []
        feasible = np.ones(len(grid), dtype=bool)
        for name in VAL:
            gold, z = sets[name]
            scores = [metrics(matrix(gold, to_canonical[predict(z, b, neg)[0]]))[0] for b in grid]
            val[name] = dict(macro_f1=[float(v[1]) for v in scores], negative_recall=[float(v[2]) for v in scores])
            feasible &= np.array(val[name]['macro_f1']) >= scores[0][1] - .005
            missed = (gold == 0) & (to_canonical[z.argmax(1)] != 0)
            m = (np.max(np.delete(z, neg, axis=1), axis=1) - z[:, neg])[missed]
            diagnostics[name] = margins(m)
            pooled.extend(m.tolist())
        diagnostics['pooled'] = margins(pooled)
        first_bad = np.flatnonzero(~feasible)
        chosen = grid[int(first_bad[0]) - 1] if len(first_bad) else grid[-1]
        result = dict(temperature=temp, chosen_bias=chosen, grid=grid, val=val,
                      val_margins=diagnostics, test={})
        print(f'\n{data["model"]}: bias={chosen:.2f}', flush=True)
        print('set       n neg | recall before->after | precision | accuracy | macro-F1 | recall diff CI | F1 diff CI')
        for name in TEST:
            gold, z = sets[name]
            p0, c0 = predict(z, 0, neg)
            p1, c1 = predict(z, chosen, neg)
            p0, p1 = to_canonical[p0], to_canonical[p1]
            before, after = report(gold, p0, c0), report(gold, p1, c1)
            diff = bootstrap(gold, p0, p1)
            changed = p0 != p1
            good = int(np.sum(changed & (p1 == 0) & (gold == 0)))
            bad = int(np.sum(changed & (p1 == 0) & (gold != 0)))
            flips = dict(changed=int(changed.sum()), became_correct_negatives=good,
                         became_wrong_negatives=bad, other=int(changed.sum()) - good - bad)
            result['test'][name] = dict(before=before, after=after, diff_ci=diff, flips=flips)
            pairs = ' | '.join(f'{before[k]:.3f}->{after[k]:.3f}' for k in [KEYS[2], KEYS[3], KEYS[0], KEYS[1]])
            cis = ' | '.join(f'[{diff[k]["ci"][0]:+.3f},{diff[k]["ci"][1]:+.3f}]' for k in [KEYS[2], KEYS[1]])
            print(f'{name:8} {len(gold):5} {before["negative_support"]:4} | {pairs} | {cis}', flush=True)
        rec = {n: result['test'][n]['diff_ci']['negative_recall']['ci'][0] for n in ['test_jb', 'test_sf']}
        f1 = {n: result['test'][n]['diff_ci']['macro_f1']['point'] for n in TEST}
        conditions = dict(positive_bias=chosen > 0, negative_recall_ci_positive={n: v > 0 for n, v in rec.items()},
                          macro_f1_within_tolerance={n: v >= -.01 for n, v in f1.items()})
        result['ship'] = dict(adopt=conditions['positive_bias'] and all(conditions['negative_recall_ci_positive'].values())
                              and all(conditions['macro_f1_within_tolerance'].values()), **conditions,
                              negative_recall_ci_lower=rec, macro_f1_point_diff=f1)
        if data['model'] in output['models']:
            raise ValueError(f'Duplicate model: {data["model"]}')
        output['models'][data['model']] = result
    # Keep the app's rescore summary (written by summarize.py) when rewriting results.json.
    if Path(out_path).exists():
        previous = json.loads(Path(out_path).read_text())
        if 'space_rescore' in previous:
            output['space_rescore'] = previous['space_rescore']
    Path(out_path).write_text(json.dumps(output, indent=2, allow_nan=False))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    s = sub.add_parser('score')
    s.add_argument('--model', required=True)
    s.add_argument('--temperature', type=float, required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--limit', type=int)
    s.add_argument('--fresh', help='directory holding the frozen fresh_*.jsonl files')
    a = sub.add_parser('analyze')
    a.add_argument('--scores', nargs='+', required=True)
    a.add_argument('--out', required=True)
    a.add_argument('--temperature', action='append', default=[], metavar='REPO=T')
    args = parser.parse_args()
    if args.command == 'score':
        score(args.model, args.temperature, args.out, args.limit, fresh_dir=args.fresh)
    else:
        try:
            temperatures = dict(item.split('=', 1) for item in args.temperature)
            temperatures = {repo: float(value) for repo, value in temperatures.items()}
        except ValueError:
            a.error('--temperature expects REPO=T')
        analyze(args.scores, args.out, temperatures)


if __name__ == '__main__':
    main()
