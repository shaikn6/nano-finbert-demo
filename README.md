**Source:** this Space's own repository is the source of truth for this code. The GitHub
copy (github.com/shaikn6/nano-finbert-demo) is behind it: it has no `eval/` or `frozen/`
folder, and its CI does not test this code.

# Financial sentiment: FinBERT small vs large

Pick a model to classify financial text and compare both app models with three
published baselines. "Significant" below means Holm-adjusted exact McNemar p < 0.05 over
all 70 paired tests. DeBERTa-large has higher accuracy than MiniLM on all seven sets, but
the difference is significant only on tweets, FiQA and NOSIBLE. On the frozen FiQA set
both app models beat all three baselines significantly; on NOSIBLE DeBERTa-large beats all
three and MiniLM beats ProsusAI/finbert and finbert-tone (not distilroberta-fin). On
SemEval-2017 headlines both app models score below ProsusAI/finbert (−8.1 and −6.8
points, unadjusted p 0.011 and 0.033), but both differences are
not significant after Holm correction (adjusted p 0.31 and 0.60). The app models show no
significant advantage over ProsusAI/finbert on SemEval, and no significant loss either. Both score above
finbert-tone there (+8.5 and +9.8 points), but not significantly after Holm correction (adjusted p 0.36 and 0.19).

Paste a sentence (Single tab) or one headline per line (Batch tab) and read the
probabilities from whichever model is selected:

- [9mark9/finbert-minilm-sentiment](https://huggingface.co/9mark9/finbert-minilm-sentiment) — MiniLM-L12, 33.4M params, fast on CPU, temperature 0.39.
- [9mark9/finbert-deberta-large-sentiment](https://huggingface.co/9mark9/finbert-deberta-large-sentiment) — DeBERTa-v3-large, 435M params, more accurate, temperature 2.36 fitted on validation slices.

Both models are loaded and warmed (one sentence each) in a background thread when the
Space starts; a call that arrives before that finishes waits for it. The latency shown is
the median of warm calls.

Both are fine-tuned on the same v3 data mix: Financial PhraseBank, finance tweets
and press-release headlines. The UI **abstains** below 70% top-class confidence
or when the input does not look like ordinary text, and flags very short, very
long and flat-probability inputs. The ordinary-text check only catches mostly-symbol strings, very long
tokens and heavy repetition; random letter strings pass it, so such input is judged by confidence alone
("asdkj qwpoe zxmcn !!!!": MiniLM abstained at 47.8%, DeBERTa-large said neutral at 87%, checked 2026-11-29). Displayed confidence is capped at ">99%".

## What was measured

**Tuned sets.** The four older sets were scored for every candidate (v1–v3, DeBERTa
seeds, roberta-large, ensembles) and decided releases: the v3 release rule was changed
after test results were seen, the DeBERTa release was gated on tweet test accuracy, the
negative-bias ship rule reads them, and MiniLM's old temperature was fitted on half of the
tweet test file. Their numbers are tuned, not held-out.

**Frozen-new sets.** Built by [`eval/fresh_sets.py`](eval/fresh_sets.py) from pinned
revisions, with the label rule fixed in that file, and frozen by SHA-256 in
[`frozen/`](frozen) before any model saw them. Each model is scored on them with one fixed
method.

<!-- BEGIN runs -->
Run history on the three frozen sets: DeBERTa-large was scored once. MiniLM, ProsusAI/finbert and finbert-tone were scored twice with the same code: the first job finished them, was cancelled by a credit outage while scoring distilroberta-fin, and its score files never left the job; its log shows only progress lines, so no number from it was seen. All four were then scored once more in one job, and that run is the one reported.
<!-- END runs -->

FiQA 2018 task 1 comes from the ungated copy `pauri32/fiqa-2018` (the TheFinAI copy is
gated) and SemEval-2017 task 5 headlines from `ChanceFocus/flare-tsa`; both give a score
in [−1, 1], cut at −0.1 / 0.1, one row per sentence and only when all its targets agree.
NOSIBLE is 2,000 machine-labelled news snippets of at most 60 words. Any text matching
PhraseBank (all agreement levels), the tweet or Jean-Baptiste files, any SEntFiN split, an
earlier fresh set, or the 8,000 NOSIBLE rows a rejected training run tried was removed
(168 SemEval headlines; no FiQA sentence).

The scores below were measured on torch 2.14.0 CPU, transformers 4.46.3 (Python 3.10),
model weights at pinned commits, a 256-token limit, HF Jobs CPU. Accuracy has a Wilson
95% interval; macro-F1 follows it. The live Space now runs torch 2.15.0 / transformers
5.24.1 (updated to clear security advisories), so its predictions can differ slightly
from this table — see the rerun note below.

<!-- BEGIN accuracy -->
| Set | Status | n | MiniLM 33M | DeBERTa-large 435M | ProsusAI/finbert | finbert-tone | distilroberta-fin |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PhraseBank AllAgree test | tuned | 340 | 97.94% [95.8, 99.0] / 0.964 | 99.41% [97.9, 99.8] / 0.993 | 96.47% [93.9, 98.0] / 0.956 | 92.06% [88.7, 94.5] / 0.906 | **100.00% [98.9, 100.0] / 1.000** |
| Finance tweets (validation file) | tuned | 2,388 | 86.43% [85.0, 87.7] / 0.830 | **90.16% [88.9, 91.3] / 0.879** | 72.53% [70.7, 74.3] / 0.668 | 74.83% [73.1, 76.5] / 0.661 | 74.96% [73.2, 76.7] / 0.706 |
| Press-release headlines | tuned | 267 | 75.28% [69.8, 80.1] / 0.590 | **78.28% [72.9, 82.8] / 0.614** | 71.16% [65.5, 76.3] / 0.559 | 67.04% [61.2, 72.4] / 0.454 | 72.28% [66.6, 77.3] / 0.506 |
| SEntFiN news headlines | tuned | 933 | 75.99% [73.1, 78.6] / 0.763 | **79.74% [77.0, 82.2] / 0.803** | 71.49% [68.5, 74.3] / 0.718 | 70.85% [67.8, 73.7] / 0.711 | 75.03% [72.2, 77.7] / 0.752 |
| FiQA 2018 posts and headlines | frozen-new | 1,110 | 61.17% [58.3, 64.0] / 0.557 | **67.84% [65.0, 70.5] / 0.620** | 49.55% [46.6, 52.5] / 0.476 | 39.19% [36.4, 42.1] / 0.394 | 54.05% [51.1, 57.0] / 0.506 |
| SemEval-2017 headlines | frozen-new | 234 | 51.28% [44.9, 57.6] / 0.499 | 52.56% [46.2, 58.9] / 0.514 | **59.40% [53.0, 65.5] / 0.543** | 42.74% [36.6, 49.1] / 0.430 | 57.69% [51.3, 63.8] / 0.551 |
| NOSIBLE news snippets (machine-labelled) | frozen-new | 2,000 | 77.40% [75.5, 79.2] / 0.768 | **80.50% [78.7, 82.2] / 0.801** | 74.25% [72.3, 76.1] / 0.744 | 69.55% [67.5, 71.5] / 0.683 | 74.70% [72.7, 76.6] / 0.739 |
<!-- END accuracy -->

<!-- BEGIN notes -->
ProsusAI/finbert and mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis were fine-tuned on Financial PhraseBank. Both likely saw PhraseBank test sentences, so their PhraseBank rows are optimistic. yiyanghkust/finbert-tone was fine-tuned on 10,000 analyst-report sentences, with no known overlap. None of the five models is known to have trained on FiQA, SemEval-2017 or NOSIBLE. Fresh sets were text-checked against the app models' training data only. NOSIBLE labels are machine-made by a multi-stage LLM pipeline per its dataset card. FiQA and SemEval labels use continuous scores cut at −0.1 and 0.1.
<!-- END notes -->

### Paired comparisons

<!-- BEGIN pairs -->
Accuracy difference (first minus second model, points) with paired bootstrap 95% CI, exact McNemar p unadjusted, and Holm-adjusted p over all 70 paired tests in this table.

| Pair | PhraseBank AllAgree test | Finance tweets (validation file) | Press-release headlines | SEntFiN news headlines | FiQA 2018 posts and headlines | SemEval-2017 headlines | NOSIBLE news snippets (machine-labelled) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MiniLM 33M − DeBERTa-large 435M | -1.5 [-3.2, +0.0] p=0.18 · Holm 1 | -3.7 [-5.1, -2.5] p<0.001 · Holm <0.001 | -3.0 [-8.2, +2.2] p=0.32 · Holm 1 | -3.8 [-6.2, -1.3] p=0.0061 · Holm 0.19 | -6.7 [-9.4, -4.3] p<0.001 · Holm <0.001 | -1.3 [-6.4, +3.8] p=0.74 · Holm 1 | -3.1 [-4.8, -1.3] p<0.001 · Holm 0.019 |
| MiniLM 33M − ProsusAI/finbert | +1.5 [-0.3, +3.5] p=0.23 · Holm 1 | +13.9 [+12.1, +15.7] p<0.001 · Holm <0.001 | +4.1 [-0.4, +8.6] p=0.13 · Holm 1 | +4.5 [+1.8, +7.2] p=0.0011 · Holm 0.043 | +11.6 [+8.6, +14.4] p<0.001 · Holm <0.001 | -8.1 [-14.1, -2.1] p=0.011 · Holm 0.31 | +3.1 [+1.3, +4.9] p=0.0012 · Holm 0.045 |
| MiniLM 33M − finbert-tone | +5.9 [+2.9, +8.8] p<0.001 · Holm 0.014 | +11.6 [+9.8, +13.4] p<0.001 · Holm <0.001 | +8.2 [+2.6, +14.2] p=0.0092 · Holm 0.28 | +5.1 [+2.3, +8.3] p=0.0014 · Holm 0.05 | +22.0 [+19.2, +24.9] p<0.001 · Holm <0.001 | +8.5 [+2.1, +15.0] p=0.015 · Holm 0.36 | +7.9 [+5.8, +9.9] p<0.001 · Holm <0.001 |
| MiniLM 33M − distilroberta-fin | -2.1 [-3.5, -0.6] p=0.016 · Holm 0.36 | +11.5 [+9.8, +13.2] p<0.001 · Holm <0.001 | +3.0 [-2.2, +8.2] p=0.33 · Holm 1 | +1.0 [-1.4, +3.4] p=0.49 · Holm 1 | +7.1 [+4.2, +9.7] p<0.001 · Holm <0.001 | -6.4 [-12.0, -0.8] p=0.044 · Holm 0.75 | +2.7 [+1.0, +4.4] p=0.0029 · Holm 0.096 |
| DeBERTa-large 435M − ProsusAI/finbert | +2.9 [+0.9, +5.0] p=0.013 · Holm 0.33 | +17.6 [+15.7, +19.6] p<0.001 · Holm <0.001 | +7.1 [+1.1, +13.1] p=0.025 · Holm 0.5 | +8.3 [+5.3, +11.1] p<0.001 · Holm <0.001 | +18.3 [+15.2, +21.4] p<0.001 · Holm <0.001 | -6.8 [-12.8, -0.9] p=0.033 · Holm 0.6 | +6.2 [+4.2, +8.3] p<0.001 · Holm <0.001 |
| DeBERTa-large 435M − finbert-tone | +7.4 [+4.4, +10.3] p<0.001 · Holm <0.001 | +15.3 [+13.5, +17.2] p<0.001 · Holm <0.001 | +11.2 [+4.9, +17.6] p<0.001 · Holm 0.03 | +8.9 [+5.8, +11.9] p<0.001 · Holm <0.001 | +28.6 [+25.7, +31.9] p<0.001 · Holm <0.001 | +9.8 [+3.0, +16.2] p=0.0059 · Holm 0.19 | +11.0 [+8.9, +13.1] p<0.001 · Holm <0.001 |
| DeBERTa-large 435M − distilroberta-fin | -0.6 [-1.5, +0.0] p=0.5 · Holm 1 | +15.2 [+13.4, +17.1] p<0.001 · Holm <0.001 | +6.0 [+0.0, +12.4] p=0.072 · Holm 1 | +4.7 [+1.9, +7.5] p=0.0021 · Holm 0.072 | +13.8 [+10.7, +16.8] p<0.001 · Holm <0.001 | -5.1 [-11.5, +0.9] p=0.14 · Holm 1 | +5.8 [+4.0, +7.8] p<0.001 · Holm <0.001 |
| ProsusAI/finbert − finbert-tone | +4.4 [+0.9, +7.9] p=0.017 · Holm 0.37 | -2.3 [-4.4, -0.3] p=0.031 · Holm 0.6 | +4.1 [-1.1, +9.4] p=0.16 · Holm 1 | +0.6 [-2.6, +3.9] p=0.75 · Holm 1 | +10.4 [+7.2, +13.4] p<0.001 · Holm <0.001 | +16.7 [+10.3, +23.1] p<0.001 · Holm <0.001 | +4.7 [+2.5, +7.0] p<0.001 · Holm 0.0017 |
| ProsusAI/finbert − distilroberta-fin | -3.5 [-5.6, -1.8] p<0.001 · Holm 0.02 | -2.4 [-4.3, -0.5] p=0.012 · Holm 0.33 | -1.1 [-6.0, +3.4] p=0.76 · Holm 1 | -3.5 [-6.2, -0.9] p=0.012 · Holm 0.33 | -4.5 [-7.4, -1.7] p=0.002 · Holm 0.072 | +1.7 [-4.3, +7.7] p=0.69 · Holm 1 | -0.4 [-2.4, +1.6] p=0.7 · Holm 1 |
| finbert-tone − distilroberta-fin | -7.9 [-10.9, -5.0] p<0.001 · Holm <0.001 | -0.1 [-2.0, +1.9] p=0.93 · Holm 1 | -5.2 [-9.4, -1.1] p=0.02 · Holm 0.42 | -4.2 [-7.1, -1.2] p=0.0094 · Holm 0.28 | -14.9 [-17.8, -12.0] p<0.001 · Holm <0.001 | -15.0 [-21.4, -8.5] p<0.001 · Holm <0.001 | -5.1 [-7.2, -3.0] p<0.001 · Holm <0.001 |
<!-- END pairs -->

Rerun check: DeBERTa-large rescored at its pinned commit (`72631d9`) reproduced every
stored logit, gold label and text hash on all eight tuned and validation slices. The same
check for MiniLM and ProsusAI/finbert is not done yet. The DeBERTa model card reports
~89.5% on tweets under transformers 5.x. This Space now runs transformers 5.24.1; tweet
accuracy has not been re-measured on 5.24.1, but an earlier 5.x run gave ~89.5%, below the
90.16% measured on 4.46.3 above.

### Official benchmark split (FLARE FiQA-SA test)

Built by [`eval/official.py`](eval/official.py) from the row map
[`eval/official_fiqasa_test.json`](eval/official_fiqasa_test.json), which was frozen in
[`frozen/official_fiqasa.sha256.txt`](frozen/official_fiqasa.sha256.txt) before the numbers
were computed. No significance test is run on this subset, so the 70-test family above is
unchanged; the table is a report only. Two sentences appear twice in the split (233
distinct sentences). No published leaderboard number is quoted here.

<!-- BEGIN official -->
FLARE FiQA-SA test split, n=235 (negative 76, neutral 18, positive 141); labels are the split's own. Every row is a sentence of the frozen FiQA set, so these numbers reuse its stored scores (no new model run); it is a re-slice of that already scored set, not new held-out data. The split's label differs from the FiQA set's label on 3 rows.

| Model | Accuracy [95% CI] | Macro-F1 | Weighted F1 |
| --- | --- | --- | --- |
| MiniLM 33M | 59.15% [52.8, 65.2] | 0.536 | 0.660 |
| DeBERTa-large 435M | 65.96% [59.7, 71.7] | 0.605 | 0.728 |
| ProsusAI/finbert | 55.74% [49.4, 62.0] | 0.530 | 0.640 |
| finbert-tone | 39.57% [33.5, 45.9] | 0.382 | 0.491 |
| distilroberta-fin | 52.34% [46.0, 58.6] | 0.495 | 0.596 |
<!-- END official -->

### Calibration and abstain

ECE uses 15 equal-width bins. Both temperatures were fitted by NLL on pooled
validation slices only (PhraseBank validation, 10% carves from the tweet and
Jean-Baptiste train files, and SEntFiN validation). MiniLM's previous fit used
half of the tweet test file and the split was never recorded. Temperature
scaling preserves the predicted class. On the frozen FiQA and SemEval sets MiniLM's
temperature makes calibration worse (ECE 0.079 → 0.152 and 0.097 → 0.245), and the new
fit is worse than the old 0.307 on PhraseBank and tweets; both are reported as measured.

<!-- BEGIN calibration -->
| Set | MiniLM ECE (T=1 → fitted) | MiniLM kept at ≥70% · accuracy of kept | DeBERTa ECE (T=1 → fitted) | DeBERTa kept at ≥70% · accuracy of kept | MiniLM previous fit T=0.307 (ECE · kept · accuracy of kept) |
| --- | --- | --- | --- | --- | --- |
| PhraseBank AllAgree test | 0.300 → 0.041 | 98% · 98.2% | 0.003 → 0.063 | 99% · 99.7% | 0.013 · 99% · 98.2% |
| Finance tweets (validation file) | 0.287 → 0.047 | 77% · 92.6% | 0.086 → 0.038 | 96% · 91.8% | 0.016 · 83% · 91.4% |
| Press-release headlines | 0.212 → 0.068 | 64% · 86.0% | 0.163 → 0.065 | 77% · 82.0% | 0.081 · 74% · 83.2% |
| SEntFiN news headlines | 0.184 → 0.067 | 75% · 82.1% | 0.181 → 0.090 | 92% · 82.9% | 0.100 · 81% · 81.7% |
| FiQA 2018 posts and headlines | 0.079 → 0.152 | 63% · 70.4% | 0.298 → 0.203 | 91% · 70.1% | — |
| SemEval-2017 headlines | 0.097 → 0.245 | 62% · 59.3% | 0.446 → 0.337 | 90% · 56.4% | — |
| NOSIBLE news snippets (machine-labelled) | 0.219 → 0.036 | 67% · 86.2% | 0.172 → 0.078 | 92% · 83.0% | — |
<!-- END calibration -->

### CPU latency

<!-- BEGIN latency -->
| Model | median ms per sentence | p90 ms | n calls |
| --- | --- | --- | --- |
| 9mark9/finbert-minilm-sentiment | 13.6 | 15.0 | 50 |
| 9mark9/finbert-deberta-large-sentiment | 367.1 | 423.2 | 50 |

Hardware: cpu-basic (HF Jobs, 2 vCPU). Median ratio (DeBERTa/MiniLM): 27.1×.
<!-- END latency -->

## Reproduce

Saved scores in [`eval/scores/`](eval/scores) contain gold labels, raw logits,
and 10-character SHA-1 text hashes in dataset order (dataset text is not
redistributed). Rescore with the pinned commits in `REVISIONS`, then rebuild the
analysis and tables:

```bash
cd eval
python fresh_sets.py build /tmp/fresh      # prints the three sha256 values in ../frozen/
python neg_bias_eval.py score --model 9mark9/finbert-minilm-sentiment --temperature 0.39 --out scores/minilm.json
python neg_bias_eval.py score --model 9mark9/finbert-minilm-sentiment --temperature 0.39 --fresh /tmp/fresh --out scores/fresh/minilm.json
# same two lines for the other four models (deberta, prosusai_finbert, finbert_tone, distilroberta_fin), --temperature 1
python neg_bias_eval.py analyze --scores scores/minilm.json scores/deberta.json --temperature 9mark9/finbert-minilm-sentiment=0.39 --temperature 9mark9/finbert-deberta-large-sentiment=2.36 --out results.json
python summarize.py
cd ..
python eval/official.py
python eval/render_readme.py
```

To measure warm single-sentence latency on the Space's CPU, run
`HARDWARE=cpu-basic python eval/latency.py --out eval/latency.json` from the repo
root, then rerun the README renderer.

## Negative-class bias test (not adopted)

**Result: a negative-class logit bias tuned on validation data did not measurably
raise negative recall on the headline sets, so the app is unchanged.**

Method ([`eval/neg_bias_eval.py`](eval/neg_bias_eval.py), raw output in
[`eval/results.json`](eval/results.json)): add a constant `b` to the negative logit
after temperature scaling. `b` was chosen on validation slices only (PhraseBank 15%
validation split, 10% carves of the tweet and Jean-Baptiste train files, SEntFiN
validation; rows that also appear in a test set removed), as the largest `b` on a
0.05 grid for which no validation slice loses more than 0.005 macro-F1. Ship rule,
fixed before testing: negative recall must rise with the paired-bootstrap 95% CI
excluding zero on both headline sets, and macro-F1 may drop at most 0.01 on any set.
Bias analysis uses the saved logits at the app temperatures, MiniLM T=0.39 and DeBERTa
T=2.36. An earlier version of this table used DeBERTa at T=1 (chosen b=0.45, 4 SEntFiN
predictions flipped); at T=2.36 the chosen b is 0.20, it again flips 4 SEntFiN predictions
with the same before and after metrics, and the verdict (not adopted) is unchanged.

Difference columns give the after − before point value and the 95% paired bootstrap
interval (2,000 resamples, seed 0) for negative recall, negative precision, accuracy
(percentage points) and macro-F1.

<!-- BEGIN bias -->
| Model, T, chosen b | Test set | n / negatives | Neg. recall % | Neg. precision % | Accuracy % | Macro-F1 | Flipped | Δ recall · Δ precision · Δ acc · Δ macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiniLM, T=0.39, b=0.15 | PhraseBank AllAgree test | 340 / 45 | 91.1 → 91.1 | 95.3 → 95.3 | 97.94 → 97.94 | 0.964 → 0.964 | 0 | no prediction changed |
| MiniLM, T=0.39, b=0.15 | Finance tweets (validation file) | 2,388 / 347 | 85.0 → 85.6 | 72.5 → 70.9 | 86.43 → 86.14 | 0.830 → 0.827 | 12 | +0.6 [+0.0, +1.5] · -1.6 [-2.7, -0.7] · -0.3 [-0.6, +0.0] · -0.003 [-0.007, +0.000] |
| MiniLM, T=0.39, b=0.15 | Press-release headlines | 267 / 12 | 16.7 → 16.7 | 66.7 → 50.0 | 75.28 → 74.91 | 0.590 → 0.584 | 1 | +0.0 [+0.0, +0.0] · -16.7 [-66.7, +0.0] · -0.4 [-1.1, +0.0] · -0.007 [-0.026, +0.000] |
| MiniLM, T=0.39, b=0.15 | SEntFiN news headlines | 933 / 259 | 72.2 → 73.0 | 85.0 → 84.4 | 75.99 → 76.10 | 0.763 → 0.764 | 4 | +0.8 [+0.0, +1.9] · -0.6 [-1.8, +0.2] · +0.1 [-0.2, +0.4] · +0.001 [-0.002, +0.005] |
| DeBERTa, T=2.36, b=0.2 | PhraseBank AllAgree test | 340 / 45 | 100.0 → 100.0 | 97.8 → 97.8 | 99.41 → 99.41 | 0.993 → 0.993 | 0 | no prediction changed |
| DeBERTa, T=2.36, b=0.2 | Finance tweets (validation file) | 2,388 / 347 | 87.9 → 87.9 | 83.1 → 83.1 | 90.16 → 90.16 | 0.879 → 0.879 | 0 | no prediction changed |
| DeBERTa, T=2.36, b=0.2 | Press-release headlines | 267 / 12 | 16.7 → 16.7 | 66.7 → 66.7 | 78.28 → 78.28 | 0.614 → 0.614 | 0 | no prediction changed |
| DeBERTa, T=2.36, b=0.2 | SEntFiN news headlines | 933 / 259 | 79.2 → 79.5 | 89.1 → 88.0 | 79.74 → 79.53 | 0.803 → 0.801 | 4 | +0.4 [+0.0, +1.3] · -1.1 [-2.6, +0.0] · -0.2 [-0.6, +0.2] · -0.002 [-0.007, +0.002] |
<!-- END bias -->

## Limits — read before quoting a number

- PhraseBank `Sentences_AllAgree` is the subset where every annotator agreed: the
  cleanest, easiest part of the benchmark. Expect lower accuracy on ambiguous text.
- The datasets define sentiment differently (tweets label bullish / bearish market
  direction), so the rows are not directly comparable.
- Known failure: "The stock closed flat at 12.40 dollars" (neutral) came back negative at
  78% from MiniLM in the audit. With the refit temperature MiniLM still ranks negative first
  (just under 70%) but now abstains; DeBERTa-large says neutral at 92% (`eval/latency.py` output).
- Both models miss most negative press-release headlines (negative recall 16.7% on
  the Jean-Baptiste test set for both). The cross-domain drop from PhraseBank to the
  headline sets is real and shown above.
- A validation-tuned negative-logit bias did not fix this (table above): the
  result is "not shown to help under this rule", not "a bias cannot help". The
  Jean-Baptiste test set has only 12 negatives, so the test has almost no power
  there, and its validation carve (5 negatives) constrained the DeBERTa bias.
- Retraining for negative-headline recall was not attempted: it needs GPU
  fine-tuning, and with 12 test negatives any gain could not be measured reliably.
- Calibration varies by model and set (see the calibration table). Treat displayed
  confidence as a rough score.
- The non-text and long-input checks are simple heuristics (letter share, word
  length, repetition, token count); they flag obvious cases, not every
  out-of-distribution input.
- English only; financial-sentence sentiment only, three classes. Training used
  96 tokens; this demo truncates at 256 tokens and 4,000 characters and notes when
  an input is longer than 96 tokens. Batch tab caps at 100 lines.
- CPU inference: the 435M model is about 27× slower per sentence. Right after a restart,
  the first call waits until the background warm-up has loaded that model.
- It labels the tone of one sentence. It does not predict prices and is not
  investment advice.

## Tests

`pip install -r requirements.txt -r requirements-test.txt && python3 -m pytest test_app.py`
is the single test suite. It covers the label-mapping, temperature-softmax,
abstain, blank-input and out-of-distribution logic with fake logits; checks that
the app's metrics table and `results.json` match accuracy and macro-F1 recomputed
from the per-row score files and that `summarize.py` reproduces `results.json`; and,
when `transformers`, `scikit-learn` and `pyarrow` are installed, loads both real
models at their pinned commits and checks their outputs on sample rows against the
saved logits and text hashes. It also recomputes every paired test from the score files,
checks the README tables against `eval/render_readme.py`, the frozen row counts, the
validation-only temperature fit, and the batch-error, empty-batch, unknown-model and
latency paths. It re-checks the official-split report, its frozen hashes, the Holm column and every significance statement above against
the score files, and the frozen manifests' row and label counts. With `FRESH_REBUILD=1` it
also rebuilds the three frozen sets from their pinned sources, checks each sha256 and byte
size against `frozen/`, and checks every stored text hash and gold label against the rebuilt
rows (the frozen data files are not committed, so this needs the downloads).

Training details, per-class results and usage code are on each model card.
Educational from-scratch version: [github.com/shaikn6/nano-finbert](https://github.com/shaikn6/nano-finbert).

## Architecture

```mermaid
flowchart LR
    A[Headline / batch] --> B[Tokenizer]
    B --> C{Model toggle}
    C -->|33M| D[MiniLM-L12<br/>T=0.39]
    C -->|435M| E[DeBERTa-v3-large<br/>T=2.36]
    D & E --> F[Softmax over id2label<br/>temperature + abstain + input checks]
    F --> G[Label + confidence / batch table]
```
