# CO3029 — Experiment log (old README, before 2026-12-06)

> **Archived document.** This is the group's old README, with its content kept unchanged as the experiment log. On 2026-12-06 the repo was reorganized:
> experiments live in `experiments/` (four topics: `lexical_and_stacking`, `specter2_first_runs`, `specter2_aligned`, `audits_h1_h2_h3`); submitted CSVs are in `submissions/history/`
> (two final submissions are in `submissions/final/`); main pipeline output is in `results/model/` and `results/analysis/`; the first SPECTER2 results are in `experiments/specter2_first_runs/results/`.
> **Links have been updated to the new locations**, but paths written in the prose and in the sample commands are still the old locations.
> The "Current version to use" section below is out of date: see [README](../README.md) and [hand-over 2026-12-06](handoffs/2026-12-06_handoff.md).

## Current version to use

- **If a choice must be locked in now**, use [`aligned_specter_upper_tail_rerank_top358_trial.csv`](../submissions/final/aligned_specter_upper_tail_rerank_top358_trial.csv), **Public 0.66879**, the top of the submission history checked on 2026-12-04. This version keeps the 358 papers of the [original title submission 0.66859](../submissions/history/aligned_specter_title_gain_60_top358.csv) and reranks them by the label 4–5 signal. The title submission uses `raw_gain` from SPECTER2 title + metadata, averaged over 5 folds × 3 seeds.
- The [version that calibrates the label distribution by venue and year](../submissions/history/aligned_specter_grade_prior_grade_prior_ensemble_top358_trial.csv) has been submitted and reached **Public 0.66640**, **0.00239** below the primary submission. This version gains **0.00227–0.00255 OOF** on three venue-matched sampling rounds, but the gain did not repeat on Public. See the [comparison table](#2026-12-04--calibrate-the-five-label-distribution-by-venue-and-year).

The three sampling rounds reuse the same OOF data. The Private score is not yet available. The later Hybrid RankNet and Qwen QLoRA experiments have not shown a gain large enough to replace the primary submission.

The [`abstract ensemble trial`](../submissions/history/aligned_specter_compact_abstract_abstract_utility_reliable_year_top358_trial.csv) reached **Public 0.66851**, **0.00028** below the leading version. Two venue-matched OOF sampling rounds gain **0.00234 / 0.00209**, and the trial submission wins **3/5 then 4/5 held-out folds**. The Private score is not yet available.

See the [experiment log](#experiment-log) for which models were tried, what they scored, and why they were kept or stopped. The historical artifact tracked in `submissions/final/` is the SPECTER2 0.65576 version.

## Final architecture

End-to-end pipeline from one paper to a submission priority.

### Goal

Assign a numeric `priority` to each of the 596 test papers so that relevant papers appear early (relevance) while worthwhile papers (`Label > 1`) are not missed (coverage). The official score is the harmonic mean of these two components. We submit `id,priority`; we do not submit predicted 1–5 labels.

External public data (e.g. abstracts), pretrained models, and third-party code may be used under the assignment Rules when identified, cited, and explained.

### Pipeline overview

```
Paper (title, venue, year, authors, doi [+ abstract if retrieved])
        │
        ▼
Feature / score branches (all target gain = (Label − 1) / 4)
  • SPECTER2 fine-tuned regressor (multiple seeds)
  • TF-IDF Ridge (± venue sample weights matching test venue mix)
  • Frozen embedding + metadata model (Ridge / LightGBM)
  • kNN-gain on embeddings (clustering-style signal)
        │
        ▼
Ensemble on out-of-fold predictions
  → s_ens, disagreement (e.g. seed / branch spread)
        │
        ├─ Selection: score_sel = s_ens − λ · disagreement
        │             keep top-k* or threshold τ* (tuned on OOF metric)
        │
        └─ Ordering:  within the shortlist only, blend normalized scores
                      (weights tuned on OOF)
        │
        ▼
priority = order_score if selected, else 0
```

### Branch roles

| Branch | Role |
|---|---|
| SPECTER2 fine-tune | Primary scientific relevance model (regression; satisfies the taught-approach requirement). |
| TF-IDF Ridge | Lexical signal; optional venue reweighting for train–test venue shift. |
| Frozen emb + metadata | Stable tabular/neural hybrid without full fine-tuning cost. |
| kNN-gain | Local preference from nearest training papers (clustering-style). |

### Selection vs ordering

Selection and reading order are **separate**:

1. **Selection** decides shortlist membership (who gets `priority > 0`).
2. **Ordering** ranks only inside the shortlist.

`k*`, `λ`, and blend weights are chosen by nested / grouped OOF validation on the competition metric—not fixed percentages copied from another team.

### Data flow in the repo

1. `data/raw/` — original Kaggle files (read-only).
2. `src/data/data.py` reads and repairs malformed input rows in memory. `scripts/package_aligned_oof_inputs.py` packages the aligned training workflow.
3. Train aligned branches on the five reference folds grouped by normalized title. Newer rankers also exclude training records with a DOI shared by their held-out rows.
4. Build ensemble + selection/ordering policy from OOF evidence.
5. Emit `id,priority` and validate with `scripts/validate_submission.py`.

### What we deliberately do not do

- Treat Public leaderboard tuning as proof of generalization.
- Use MMR / diversity reranking as the coverage mechanism (coverage is recall of worthwhile papers under the Evaluation metric).
- Submit discrete 1–5 labels instead of continuous priorities.

## Experiment log

### Recorded Kaggle results

The Public scores below come from screenshots or notes kept by the group. The Private score of every run is not yet available. Newer trials use OOF to evaluate how papers are selected and ordered. Public scores are recorded separately to track results that have been submitted.

| Submission or method | Public | Notes |
|---|---:|---|
| [`aligned_specter_upper_tail_rerank_top358_trial.csv`](../submissions/final/aligned_specter_upper_tail_rerank_top358_trial.csv) | **0.66879** | Highest Public score recorded. Keeps the same 358 papers as the title submission, and changes the order using the model that predicts label 4–5. |
| [`aligned_specter_title_gain_60_top358.csv`](../submissions/history/aligned_specter_title_gain_60_top358.csv) | 0.66859 | Original title baseline. 358/596 papers, 15 title + metadata training runs. |
| [Compact abstract ensemble](../submissions/history/aligned_specter_compact_abstract_abstract_utility_reliable_year_top358_trial.csv) | 0.66851 | 0.00028 below the primary submission. |
| [Ensemble that calibrates the label distribution by venue and year](../submissions/history/aligned_specter_grade_prior_grade_prior_ensemble_top358_trial.csv) | 0.66640 | Submission `59344759`. 0.00239 below the primary submission and 0.00211 below the abstract submission. |
| [`specter2_hybrid_worthwhile_top358.csv`](../submissions/history/specter2_hybrid_worthwhile_top358.csv) | 0.66476 | Selects 358 papers, replacing 10 papers relative to the 0.66879 submission. |
| Rank blend recorded in the previous README version | 0.65898 | The corresponding CSV name has not been confirmed. |
| `specter2_cleaned.csv` | 0.65862 | Public baseline before the multi-seed title submission. |
| `03_adjusted_specter2_75_25.csv` | 0.65849 | Submitted blend. |
| `submission_abstract_multiseed_v3.csv` | 0.65662 | SPECTER2 with abstracts, the run before folds were aligned. |
| `blend_s2_knn_a0.9_k360.csv` | 0.65660 | SPECTER2 + kNN, selects 360 papers. |
| `blend_s2_tfidf_a0.9_k380.csv` | 0.65636 | SPECTER2 + TF-IDF, selects 380 papers. |
| [`specter2_priority.csv`](../submissions/history/specter2_priority.csv) | 0.65576 | Historical artifact, threshold 0.25, selects 333 papers. Has a [manifest](../submissions/history/specter2_priority_manifest.json) and a [registry](../submissions/registry.csv). |
| `specter2_seeds_lam0.25_k380.csv` | 0.65502 | Multi-seed version before the aligned run, selects 380 papers. |
| [`specter2_v2_expected_hm.csv`](../submissions/history/specter2_v2_expected_hm.csv) | 0.64859 | Selects 417 papers according to the CSV downloaded from Kaggle. |
| [`bge_lexical_nested_v2.csv`](../submissions/history/bge_lexical_nested_v2.csv) | 0.63258 | BGE + lexical. |
| [`stacked_ridge_alpha5_threshold025.csv`](../submissions/history/stacked_ridge_alpha5_threshold025.csv) | 0.61972 | Stacked Ridge, alpha 5, threshold 0.25. |
| [`aligned_specter80_ordinal20_top358_trial.csv`](../submissions/history/aligned_specter80_ordinal20_top358_trial.csv) | Not yet recorded | Trial CSV checked and contains all 596 IDs. Selects 358 papers, overlapping the primary submission on 355 papers. |
| `rank_blend_specter2_75_bge20_stack5_top333.csv`, `rank_blend_top_candidate_80_abstract20_top333.csv`, `rank_blend_best90_bge10_top333.csv` | Not yet checked file by file | Three local rank-blend CSVs. The recorded 0.65898 is kept on its own row until the file name is confirmed. |

The SHA-256 of the reranked 0.66879 CSV is `560727dff08506f98c961ca992744b74da508a39224a6edd83bddc5cc397d426`.
The SHA-256 of the original title 0.66859 CSV is `08542d6c6fd0906ef2ceeee671ac5784219f72fedb27c9e7f20dfe8c7e4ab99b`. Checked CSVs are in [`submissions/candidates/`](../submissions/history) and [`submissions/submitted/`](../submissions/history), with recorded scores and hashes in the [registry](../submissions/registry.csv). Git ignores new candidates by default. Result ZIPs and most of the OOF output in `results/experiments/` are kept locally so the runs can be repeated.

### Venue-matched OOF

The same 500 paired samples, each with 298 OOF papers, drawn at the test rates of CAV, KR, LICS, and LPNMR. By default, 60% of papers are selected by score, corresponding to 358/596 on the test set. The Δ column is versus SPECTER2 title at the same selection rate. Samples may share papers and are used to check stability. This score uses a different protocol from the Kaggle Public or Private score.

| Experiment | Mean OOF | Δ | Conclusion |
|---|---:|---:|---|
| Multi-seed SPECTER2 title, top 358 | **0.62559** | 0 | Comparison baseline and source of the primary CSV. |
| Same model, top 333 | 0.62381 | −0.00178 | Top 358 wins 61.6% of samples. |
| Same model, top 387 | 0.62469 | −0.00090 | Compares sensitivity to the number of papers. |
| SPECTER2 ordinal, 5 folds × 1 seed | 0.62107 | −0.00452 | Trains four label thresholds. The standalone version is stopped. [Kaggle](https://www.kaggle.com/code/lancheese1906/co3029-specter-ordinal-oof) |
| 80% title + 20% ordinal | 0.62631 | +0.00072 | Wins 4/5 folds and 60.6% of samples. A trial CSV was exported separately; the primary submission is still preferred. |
| Residual calibration from venue, year, and title structure | 0.62545 | −0.00014 | Ridge fit inside each outer fold, with a small shrinkage calibration. Stopped. |
| Residual calibration that also adds a kernel and abstracts that are reliable enough | 0.62540 | −0.00019 | Stopped. |
| Standalone MiniLM + TF-IDF ordinal | 0.60500 | −0.02059 | Four logistic heads on a frozen embedding and lexical features. Stopped. |
| 80% title + 20% MiniLM ordinal | 0.62484 | −0.00075 | Stopped. |
| Standalone author history | 0.52038 | −0.10521 | Ridge on normalized names, using labels from the other folds. |
| Title + author-history calibration | 0.62488 | −0.00071 | There is a history signal for 49.1% of OOF papers. Stopped. |
| 80% title + 20% author-history model | 0.62510 | −0.00049 | Stopped. |
| LambdaRank on title, ordinal, and metadata scores | 0.57158 | −0.05401 | LightGBM learns to rank inside each outer fold. Stopped. |
| 75% title rank + 25% LambdaRank | 0.62567 | +0.00008 | Below the pure title-rank baseline of 0.62587. Stopped. |
| Pairwise MLP on frozen BGE + MiniLM | 0.59910 | −0.02649 | 5 folds × 3 seeds. The standalone version is stopped. |
| 75% title + 25% pairwise MLP | 0.62548 | −0.00011 | Stopped. |
| Standalone DeBERTa-v3-small pairwise | 0.57457 | −0.05102 | Title, venue, year. Fine-tune the last two layers, 5 folds × 3 epochs. This configuration is stopped. [Kaggle](https://www.kaggle.com/code/lancheese1906/co3029-deberta-pairwise) |
| 75% title + 25% DeBERTa pairwise | 0.62465 | −0.00094 | Wins 2/5 folds. The notebook does not export a CSV. |

### OOF of experiments before the venue mix was fixed

These trials also use 500 paired samples, each with 298 papers from venues that appear in the test set, drawn at random from the OOF distribution. Compare each row with the exact baseline and selection rate recorded in the table.

| Experiment | Baseline under the same protocol | OOF | Δ | Conclusion |
|---|---:|---:|---:|---|
| BGE two-head meta-stack | 0.61883 (BGE rank) | 0.61718 | −0.00165 | BGE nested native reaches 0.61625, one-head Ridge reaches 0.61688. |
| Title + abstract, select 60% by raw gain | 0.63335 (title) | 0.62953 | −0.00383 | Abstracts do not give a stable gain. |
| Rank blend 80% title + 20% abstract, rate 333/596 | 0.63119 (title raw) | 0.63236 | +0.00117 | Wins 3/5 folds. |
| Rank blend 85% title + 15% BGE, rate 333/596 | 0.63119 (title raw) | 0.63246 | +0.00126 | Wins 3/5 folds. |
| Ridge stack of title, abstract, and BGE, rate 333/596 | 0.63119 (title raw) | 0.63176 | +0.00056 | Wins 3/5 folds. |
| Blend in 20% abstract only when the title match is ≥ 0.95, rate 333/596 | 0.63119 (title raw) | 0.63192 | +0.00072 | Wins 3/5 folds. The test set has 405/596 papers that reach this match level. |
| Select papers by `P(Label > 1)`, order by gain, rate 60% | 0.63336 (rank title) | 0.63126 | −0.00211 | Stop selecting by probability alone. |
| Select by 75% gain rank + 25% probability rank, rate 60% | 0.63336 (rank title) | 0.63387 | +0.00051 | Wins 3/5 folds. |
| Blend 20% BGE + TF-IDF + metadata kernel, rate 60% | 0.63336 (rank title) | 0.63394 | +0.00058 | Wins 3/5 folds. |
| Blend the kernel and use both gain and probability to select, rate 60% | 0.63336 (rank title) | 0.63483 | +0.00146 | Wins 4/5 folds and 63% of samples. The gain is small, so the pure title version is kept. |

On the group of 1,364 OOF papers whose abstract is at least 100 characters and whose title similarity is ≥ 0.95, the score computed on the whole group is **0.60074** for title and **0.60012** for title + abstract. When only the venue is filtered and the score is computed on all 2,038 OOF papers, the two scores are **0.61681** and **0.61349** at the selection rate 333/596.

### 2026-12-03 — Select the paper count from estimated relevance and coverage

Keep the `raw_gain` order from SPECTER2 title. Fit a linear regression to calibrate gain and a logistic regression to calibrate `P(Label > 1)`. Each outer fold has four calibration groups; each paper receives a prediction from a calibration model that held that paper's title group out of the fit set. Search for a cutoff in the 55–70% range using the harmonic mean of estimated relevance and coverage. Also try taking the midpoint between the estimated cutoff and the 358 baseline.

The new protocol draws 500 venue-matched OOF lists, each with 596 papers. Papers are selected and ordered on the full list, then the metric is computed separately on the two halves of 298 papers and averaged. Another 500 lists are drawn at random from venues present in the test set. Both sampling methods use the same lists and the same split for every option. This protocol differs from the tables above, where selection happens on each 298-paper sample.

| Option | Paper count if applied to the test set | Two-half venue-matched OOF | Δ versus top 358 | Two-half OOF, random draw |
|---|---:|---:|---:|---:|
| Current top 358 | 358 | **0.62612** | 0 | 0.63259 |
| Top 333 | 333 | 0.62433 | −0.00178 | 0.63020 |
| Top 387 | 387 | 0.62541 | −0.00070 | 0.63367 |
| Adaptive cutoff | 371 | 0.62513 | −0.00099 | 0.63223 |
| Midpoint between the adaptive cutoff and top 358 | 364 | 0.62560 | −0.00052 | 0.63250 |

The adaptive cutoff wins **4/5 folds** when scored inside each held-out group, but wins only **32.4%** of the venue-matched lists. When the paper count rises from 358 to 387, coverage rises from **0.78607** to **0.82779**, while relevance falls from **0.52084** to **0.50304**. The 358-paper version is kept. The experiment has not been submitted to Kaggle and does not export a new CSV.

Rerun with [`scripts/evaluate_adaptive_cutoff.py`](../experiments/lexical_and_stacking/scripts/evaluate_adaptive_cutoff.py). The local report is saved at `experiments/lexical_and_stacking/results/adaptive_cutoff/` and includes `summary.csv`, `paired_halves.csv`, `test_expected_curve.csv`, and `decision.json`.

### 2026-12-03 — Check the shortlist and rerank by label 4–5 probability

Keep the 358/596 rate. Train logistic models inside each outer fold, using the SPECTER2 title score, the SPECTER2 ordinal score, the BGE + TF-IDF kernel, and metadata. Each OOF paper is scored by the model that held that paper's title group out of the fit set. The reranked version keeps the selected list unchanged and adds to `raw_gain` a portion of the gap between the probability of label ≥ 4 from the full model and from a reference model that uses only `raw_gain`.

| Option | Two-half venue-matched OOF | Δ versus the primary submission | Two-half OOF, random draw | Held-out fold wins |
|---|---:|---:|---:|---:|
| Current SPECTER2 title | 0.62612 | 0 | 0.63259 | — |
| Filter very confident frontmatter | 0.62612 | 0 | 0.63259 | wins 0/5 folds |
| Lower the selection score when `P(Label > 1) < 0.55` | 0.62671 | +0.00059 | 0.63255 | wins 4/5 folds |
| 80% title + 10% ordinal + 10% kernel | 0.62629 | +0.00017 | 0.63324 | wins 2/5 folds |
| 80% title + 20% ordinal, the earlier trial | 0.62703 | +0.00092 | 0.63315 | wins 2/5 folds |
| Rerank the 358 papers by the label 4–5 signal | 0.62621 | +0.00010 | 0.63271 | wins 3/5 folds |

The frontmatter filter catches exactly 19 label-1 papers in train. All 4 items identified in the test set were already outside the top 358, so this filter produces the same result as the original title submission. The reranked version wins 64.0% of the venue-matched lists and 67.4% of the random lists, with a small mean gain. The trial CSV later reached **Public 0.66879**, **0.00020** above the original title submission. The ordinal version has a higher mean in the paired-sample trial and wins 2/5 held-out folds.

Rerun with [`shortlist_verifier.py`](../experiments/specter2_aligned/scripts/shortlist_verifier.py) using the SPECTER2 ZIP, the BGE ZIP, and the output of the [ordinal notebook](https://www.kaggle.com/code/lancheese1906/co3029-specter-ordinal-oof). Local results are in `experiments/specter2_aligned/results/shortlist_verifier/`.

### 2026-12-03 — Combine ordinal selection with label 4–5 ordering

Compare three blends against the title version, title + ordinal 80/20, and the reranked 0.66879 version. All three keep 358/596. Use two sampling seeds; each sampling seed has 500 venue-matched lists and 500 random lists. Each list is selected first, then scored on two halves of 298 papers. The separate per-fold check uses the groups held out of the reranking model's fit step.

| Select papers → order them | venue-matched OOF, sampling seed 42 / 137 | Δ versus the 0.66879 rerank, sampling seed 42 / 137 | Held-out fold wins versus the rerank |
|---|---:|---:|---:|
| Title → title + label 4–5 calibration | 0.62621 / 0.62711 | 0 / 0 | Baseline |
| Ordinal 80/20 → ordinal 80/20 | 0.62703 / 0.62759 | +0.00082 / +0.00048 | Reference |
| Ordinal 80/20 → title + label 4–5 calibration | 0.62708 / 0.62761 | +0.00086 / +0.00051 | wins 2/5 folds on both sampling seeds |
| Title → ordinal 80/20 + label 4–5 calibration | 0.62618 / 0.62706 | −0.00003 / −0.00004 | wins 3/5 folds on both sampling seeds |
| Ordinal 80/20 → ordinal 80/20 + label 4–5 calibration | 0.62704 / 0.62757 | +0.00083 / +0.00046 | wins 3/5 then 2/5 folds |

The blend that uses ordinal to select and the calibrated title to order has the highest mean on both venue-matched sample sets. The gain over standalone ordinal is only about 0.00003–0.00004, and the blend wins 2/5 held-out folds against the reranked version. It is not stable enough to export a new CSV. Rerun with [`ensemble_best_components.py`](../experiments/specter2_aligned/scripts/ensemble_best_components.py); the local report is in `experiments/specter2_aligned/results/ensemble_best_components/`.

### 2026-12-03 — Learn per-paper ensemble weights

Try replacing the fixed ratio with a Ridge model that learns ordinal and abstract weights from OOF predictions. The per-paper model uses venue, year, the probability `Label > 1`, and the disagreement among branches. The reference model learns one shared set of weights on each fit. Both keep title at least 50%, use the abstract only when the title match is ≥ 0.95 and the abstract meets the minimum length, select 358 papers, and keep the ordering mechanism of the 0.66879 version. The weight fit uses a group split inside each outer fold.

| Option | venue-matched OOF, sampling seed 42 / 137 | Random-draw OOF, sampling seed 42 / 137 | Held-out fold wins versus 0.66879 |
|---|---:|---:|---:|
| Label 4–5 rerank, Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63271 / 0.63322 | Baseline |
| Select by ordinal 80/20 and order by the 0.66879 version | 0.62708 / 0.62761 | 0.63321 / 0.63355 | wins 2/5 folds on both sampling seeds |
| Shared weights learned by Ridge | 0.62654 / 0.62709 | 0.63191 / 0.63246 | wins 2/5 folds on both sampling seeds |
| Per-paper weights | 0.62653 / 0.62704 | 0.63161 / 0.63225 | wins 1/5 folds on both sampling seeds |

Per-paper weights reduce the gain-prediction MSE from 0.06219 to 0.06122 on 2,038 OOF papers that share a venue with the test set, but the metric falls on the random samples and on the held-out folds. On the test set, this method replaces 6/358 papers, with mean weights of about 62.5% title, 27.7% ordinal, and 9.8% abstract. This direction is stopped; no CSV has been exported and nothing has been submitted to Kaggle. Rerun with [`contextual_mixture.py`](../experiments/specter2_aligned/scripts/contextual_mixture.py); the local report is in `experiments/specter2_aligned/results/contextual_mixture/`.

### 2026-12-03 — Propagate scores on the paper graph

Build a graph of the 20 nearest papers by cosine similarity of the stored BGE title embeddings. Use the labels of the fit set in each fold to compute the portion of gain that deviates from the venue mean, then propagate the residual along the edges for 20 steps. Compare with one-step kNN on the same neighbor set. The graph is built from the fit papers. When scoring a held-out paper or a test paper, drop neighbors that share a DOI or a normalized title. This trial uses data and embeddings already on hand. Citation counts from outside have not been fetched, because the Rules passages currently on hand do not confirm how this source may be used.

| Option | venue-matched OOF, sampling seed 42 / 137 | Random-draw OOF, sampling seed 42 / 137 |
|---|---:|---:|
| Label 4–5 rerank, Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63271 / 0.63322 |
| Standalone one-step kNN | 0.59498 / 0.59592 | 0.60261 / 0.60327 |
| Standalone multi-step graph | 0.58942 / 0.59015 | 0.59540 / 0.59592 |
| Select with 85% title + 15% kNN | 0.62544 / 0.62635 | 0.63285 / 0.63322 |
| Select with 85% title + 15% graph | 0.62599 / 0.62679 | 0.63295 / 0.63343 |

Both blends still order papers with the label 4–5 model. The graph version beats the kNN version when blended with title, but it is about 0.00022–0.00031 below the 0.66879 version on venue-matched samples and wins only 2/5 held-out folds. If applied to the test set, the graph version replaces 4 of the 358 papers. This direction is stopped and no CSV has been exported. Rerun with [`topic_graph.py`](../experiments/specter2_aligned/scripts/topic_graph.py); the local report is in `experiments/specter2_aligned/results/topic_graph/`.

### 2026-12-03 — Learn selection and ordering scores from relevance and coverage

Train two outputs on the title, ordinal, kernel, and metadata scores. Both start from the title + ordinal 80/20 score and learn a calibration bounded by ±0.08. Train 120 steps on each fit, on lists of at most 96 papers at the test venue mix. The loss approximates the ranking step and top selection with a sigmoid, then maximizes the harmonic mean of relevance and coverage. When scoring OOF, switch back to discrete selection and the true metric. Each fit holds out of the training set the title group and DOI of the papers used for scoring.

| Option | venue-matched OOF, sampling seed 42 / 137 | Random-draw OOF, sampling seed 42 / 137 | Held-out fold wins versus 0.66879 |
|---|---:|---:|---:|
| Label 4–5 rerank, Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63271 / 0.63322 | Baseline |
| Select by ordinal 80/20 and order by the 0.66879 version | 0.62708 / 0.62761 | 0.63321 / 0.63355 | wins 2/5 then 2/5 folds |
| Learn both selection and ordering | 0.62624 / 0.62727 | 0.63303 / 0.63344 | wins 3/5 then 4/5 folds |
| Keep the title list, learn only the order | 0.62599 / 0.62686 | 0.63243 / 0.63293 | wins 2/5 then 3/5 folds |

The model that learns both steps is about 0.00002–0.00016 above the 0.66879 version on the venue-matched samples, but 0.00034–0.00084 below the fixed blend on those two sample sets. If applied to the test set, it replaces 3 of the 358 papers. No CSV has been exported and nothing has been submitted to Kaggle. Rerun with [`direct_metric_ranker.py`](../experiments/specter2_aligned/scripts/direct_metric_ranker.py); the local report is in `experiments/specter2_aligned/results/direct_metric_ranker/`.

### 2026-12-03 — Reweight training by the test venue mix

Compare an ordinary fit with a fit weighted by `sqrt(venue rate in the test set / venue rate in the fit set)`. Clip the factor to `[0.25, 2]` before normalizing the mean to 1. The test rate uses venue only, and the train-side rate is computed separately inside each fold's fit set. The control is run first on the BGE + TF-IDF + metadata kernel. Both blends use 80% title score and 20% kernel score to select 358 papers, and keep the order of the reranked 0.66879 version.

| Option | venue-matched OOF, sampling seed 42 / 137 | Random-draw OOF, sampling seed 42 / 137 |
|---|---:|---:|
| Label 4–5 rerank, Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63271 / 0.63322 |
| Standalone kernel, no reweighting | 0.61818 / 0.61931 | 0.62646 / 0.62699 |
| Standalone kernel, reweighted | 0.61783 / 0.61880 | 0.62618 / 0.62663 |
| 80% title + 20% ordinary kernel | 0.62578 / 0.62660 | 0.63276 / 0.63328 |
| 80% title + 20% reweighted kernel | 0.62626 / 0.62719 | 0.63302 / 0.63348 |

The reweighted-kernel blend is slightly above the ordinary-kernel blend. Versus the reranked 0.66879 version, the gain on venue-matched samples is only 0.00004–0.00008, and it wins 2/5 held-out folds on both sampling seeds. No CSV has been exported from the local control.

The main experiment fine-tunes the last two layers of SPECTER2 with **5 fold pairs**, the same seed, data, loss, and 3 epochs. Only the loss weights change between the two runs in each pair. The [Kaggle notebook](https://www.kaggle.com/code/lancheese1906/co3029-specter-venue-weighted) was initially waiting for a GPU. On recheck, Kaggle reported that the session had been canceled and there was no GPU result yet. The comparison script is [`evaluate_venue_weighted.py`](../experiments/specter2_aligned/scripts/evaluate_venue_weighted.py), using `--local-kernel-control` to rerun the local control.

### 2026-12-03 — Diagnose whether selection or ordering is the gap

Use 500 venue-matched OOF lists, each with 596 papers; select on the full list and score the two halves. Keep the top 358 for comparison. The two oracle rows use the true validation labels to measure the diagnostic headroom; they are not models to submit.

| Option | OOF | Relevance | Coverage |
|---|---:|---:|---:|
| Current reranked version | 0.62697 | 0.52179 | 0.78647 |
| Oracle rerank of the same 358 papers | 0.64612 | 0.54877 | 0.78647 |
| Oracle that selects and reranks 358 papers | 0.75302 | 0.60890 | 0.98763 |

CAV and LICS account for about 84% of the missed worthwhile papers with label ≥ 2 in these lists. Most of the observed headroom is in the selection step. The next direction is to check a selection model on CAV/LICS cases near the cutoff, with the ordering kept the same between the two versions being compared. Rerun the diagnosis with [`diagnose_top358.py`](../experiments/specter2_aligned/scripts/diagnose_top358.py); the local report is in `experiments/specter2_aligned/results/top358_diagnosis/`.

### 2026-12-03 — Reselect CAV/LICS papers near the top-358 boundary

Train a logistic model that separates `Label = 1` from `Label > 1` on CAV/LICS papers. Each model upweights fit papers whose `raw_gain` is near the cutoff, and uses predictions from the same-fold base models, together with the BGE + TF-IDF kernel and metadata. OOF predictions hold the title groups and DOIs out of the selection model's fit step. Consider swaps only inside 10% of the list on each side of the cutoff, at most 4 papers per venue across 596 rows. Keep the paper count of each venue and the relative order of the papers that are kept, following the 0.66879 version.

| Option | venue-matched OOF, sampling seed 42 / 137 | Random-draw OOF, sampling seed 42 / 137 | Papers replaced on the test set |
|---|---:|---:|---:|
| Label 4–5 rerank, Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63271 / 0.63322 | 0 |
| Blend the gain rank and the probability rank of the CAV/LICS model | 0.62648 / 0.62742 | 0.63264 / 0.63310 | 5 |
| CAV/LICS model, swap only if the probability rises by ≥ 0.10 and raw gain falls by ≤ 0.05 | 0.62555 / 0.62652 | 0.63222 / 0.63269 | 2 |
| General selection model, under the same swap condition | 0.62589 / 0.62683 | 0.63307 / 0.63354 | 3 |

The rank-blend option gains **0.00026–0.00032** on venue-matched samples, but falls on the random samples. On average, over one 596-paper list, it adds about **0.25–0.26 label 4–5 papers**, while the number of CAV/LICS papers with label ≥ 2 does not rise. Coverage stays at about 0.786. Because the goal of recovering worthwhile (label 2–5) papers was not met, no new CSV has been exported. Rerun with [`cav_lics_margin.py`](../experiments/specter2_aligned/scripts/cav_lics_margin.py); the local report is in `experiments/specter2_aligned/results/cav_lics_margin/`.

### 2026-12-03 — Fine-tune SPECTER2 specifically for coverage

Train a binary `Label > 1` branch from the same SPECTER2 revision and the same 5 folds. Fine-tune the last two layers for 3 epochs, using one seed per fold and removing DOIs that overlap validation from the fit set. The [Kaggle notebook](https://www.kaggle.com/code/lancheese1906/co3029-specter-coverage) has finished all 5 folds. The original branch uses two objectives and an average of 3 seeds, so this comparison evaluates the complete configuration of the two branches and does not isolate the effect of the binary loss.

| OOF set | Original-head AUC | Coverage-branch AUC |
|---|---:|---:|
| 2,038 papers in the test venues | 0.80785 | 0.76982 |
| 1,261 CAV/LICS papers | 0.77553 | 0.73898 |
| 321 CAV/LICS papers near the cutoff | 0.52269 | 0.49166 |

| How the 358 papers are selected, keeping the label 4–5 order | venue-matched OOF, sampling seed 42 / 137 | venue-matched coverage, sampling seed 42 / 137 |
|---|---:|---:|
| Reranked 0.66879 version, select by gain | 0.62621 / 0.62711 | 0.78607 / 0.78644 |
| Use only the probability from the coverage branch | 0.61052 / 0.61177 | 0.75749 / 0.75829 |
| 80% gain rank + 20% coverage rank | 0.62570 / 0.62659 | 0.78362 / 0.78404 |
| Swap only CAV/LICS papers near the cutoff, using the coverage rank | 0.62464 / 0.62559 | 0.78192 / 0.78237 |
| 80% gain rank + 20% original-head probability rank | 0.62634 / 0.62727 | 0.78639 / 0.78684 |

The coverage branch does not recover any additional worthwhile (label 2–5) papers. The original-head blend is slightly above the baseline on venue-matched samples, but it wins only 1/5 held-out folds. The experiment is stopped; no CSV has been exported and nothing has been submitted to Kaggle. Rerun with [`evaluate_coverage.py`](../experiments/specter2_aligned/scripts/evaluate_coverage.py); the local report is in `experiments/specter2_aligned/results/coverage_kaggle_output/`.

### 2026-12-03 — Encode the start and end of the abstract separately

Encode the first 96 words and the last 96 words with frozen MiniLM, at most 144 tokens per part. Use only abstracts whose title match is ≥ 0.95 and whose length is at least 100 characters, 1,642 train papers and 405 test papers in total. Concatenate the embeddings of the two parts into the existing kernel. Compare two Ridge kernel versions on the same 5 folds, the same fit set, and the same regularization. The kernel uses the content only when both papers being compared have an abstract that meets the condition.

| Option | venue-matched OOF, sampling seed 42 / 137 | Random-draw OOF, sampling seed 42 / 137 |
|---|---:|---:|
| Label 4–5 rerank, Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63271 / 0.63322 |
| Standalone title kernel | 0.61818 / 0.61931 | 0.62646 / 0.62699 |
| Standalone title kernel + two abstract parts | 0.61940 / 0.62025 | 0.62625 / 0.62663 |
| Select with 80% SPECTER2 title + 20% title kernel | 0.62578 / 0.62660 | 0.63276 / 0.63328 |
| Select with 80% SPECTER2 title + 20% kernel that includes the abstract | 0.62564 / 0.62658 | 0.63317 / 0.63355 |
| Use only the score gap from adding the abstract to calibrate the selection step | 0.62587 / 0.62674 | 0.63301 / 0.63343 |

The abstract improves the standalone kernel on venue-matched samples, but when it is used to select papers for SPECTER2, both methods are below the 0.66879 baseline on those samples and on the held-out folds. Blending the full kernel score would replace 7/358 test papers; using only the score gap would replace 1/358. No CSV has been exported and nothing has been submitted to Kaggle. Rerun with [`abstract_sections.py`](../experiments/specter2_aligned/scripts/abstract_sections.py); the local report is in `experiments/specter2_aligned/results/abstract_sections/`.

### 2026-12-03 — Transfer selection slots across venues near the cutoff

Calibrate gain and `P(Label > 1)` with Ridge and logistic regression on the held-out groups inside each outer fold. Use the title score, ordinal score, kernel, year, and venue. Each swap takes the selected paper with the lowest title score in one venue and replaces it with the unselected paper with the highest title score in another venue, inside a 10% window on each side of the cutoff. Keep a total of 358 papers and use the label 4–5 model to order them. The main option allows at most four swaps, and accepts a swap only if the estimated total score and estimated coverage rise, while estimated relevance falls by at most 0.002 from the start. The control prioritizes estimated coverage.

| Option | venue-matched OOF, sampling seed 42 / 137 | Random-draw OOF, sampling seed 42 / 137 | venue-matched coverage, sampling seed 42 / 137 |
|---|---:|---:|---:|
| Label 4–5 rerank, Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63271 / 0.63322 | 0.78607 / 0.78644 |
| Swap slots to raise coverage | 0.62608 / 0.62707 | 0.63242 / 0.63302 | 0.78615 / 0.78665 |
| Swap slots by the estimated total score | 0.62621 / 0.62725 | 0.63262 / 0.63311 | 0.78636 / 0.78693 |

Swapping by the total score recovers a little coverage, but the gain is offset by a drop in relevance. The venue-matched score is nearly tied at sampling seed 42 and rises only 0.00014 at sampling seed 137. The random score falls at both sampling seeds. On the test set, the main option proposes moving 3 slots from LICS to CAV (+1) and LPNMR (+2). No CSV has been exported and nothing has been submitted to Kaggle. Rerun with [`venue_slot_trades.py`](../experiments/specter2_aligned/scripts/venue_slot_trades.py); the local report is in `experiments/specter2_aligned/results/venue_slot_trades/`.

### 2026-12-03 — SPECTER2 embeddings with the classification adapter

Encode the same 3,090 titles with frozen SPECTER2 base, with the [Ai2 classification adapter](https://huggingface.co/allenai/specter2_classification) turned on or off at revision `d843816b414a856d9a5268d5865f188bb589e6e1`. Train control pairs on 5 folds with the same fit set, filtering DOIs that overlap validation. Try both a linear head and a kernel that includes TF-IDF/metadata. When blending 20% of the new branch's score, change only the step that selects 358 papers and keep the label 4–5 ordering model.

| Option | venue-matched OOF, sampling seed 42 / 137 |
|---|---:|
| Label 4–5 rerank, Public baseline 0.66879 | 0.62621 / 0.62711 |
| Linear head from the base | 0.60246 / 0.60330 |
| Linear head from the classification adapter | 0.60747 / 0.60807 |
| 80% title + 20% linear head from the base | 0.62646 / 0.62730 |
| 80% title + 20% linear head from the adapter | 0.62598 / 0.62684 |
| Kernel from the base | 0.61185 / 0.61250 |
| Kernel from the classification adapter | 0.61600 / 0.61663 |
| 80% title + 20% kernel from the base | 0.62600 / 0.62680 |
| 80% title + 20% kernel from the adapter | 0.62528 / 0.62617 |

The adapter improves both standalone branches by about 0.004–0.005 OOF. After blending, both adapter branches are below the corresponding base blend on venue-matched samples. The linear-head blend from the adapter wins 4/5 then 3/5 held-out folds, but the mean venue-matched score falls by about 0.00024–0.00026 versus 0.66879. No CSV has been exported and nothing has been submitted to Kaggle. Run with [`specter_adapter_ablation.py`](../experiments/specter2_aligned/scripts/specter_adapter_ablation.py), adding `--linear-probe` for the linear control. This run uses `adapters==1.0.1` and `transformers==4.45.2` on a separate dependency path, and does not change the main environment. The local report is in `experiments/specter2_aligned/results/specter_adapter_ablation/`.

### 2026-12-03 — Fine-tune the adapter with the five-label distribution

Fine-tune the classification adapter and the last four encoder layers of SPECTER2, 3 epochs and one seed per fold. The loss is cross-entropy over the five labels plus an auxiliary loss for the four ordinal thresholds. Derive expected gain from the softmax distribution, then evaluate the standalone branch and two ways of blending 35% into the selection step or into both selection and ordering. Keep a total of 358 papers. Add 500 samples per sampling seed that match the test `venue × year` at the same time. Lists are still selected first and then scored on the two halves. [Kaggle](https://www.kaggle.com/code/lancheese1906/co3029-specter-grade-distribution)

| Option | venue-matched OOF, sampling seed 42 / 137 | OOF matched on venue and year, sampling seed 42 / 137 |
|---|---:|---:|
| Label 4–5 rerank, Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 |
| Standalone five-label distribution | 0.61133 / 0.61249 | 0.61967 / 0.61833 |
| Blend 35% into the selection step | 0.62601 / 0.62697 | 0.63331 / 0.63175 |
| Blend 35% into both selection and ordering | 0.62626 / 0.62729 | 0.63374 / 0.63212 |

The blend of both selection and ordering gains only 0.00005–0.00018 on the venue-matched check and wins 1/5 held-out folds at each sampling seed. The standalone branch's AUC for `Label > 1` is 0.78841, compared with 0.80785 for the current head. No CSV was exported this time. See [`evaluate_grade_distribution.py`](../experiments/specter2_aligned/scripts/evaluate_grade_distribution.py) and the local report in `experiments/specter2_aligned/results/grade_distribution_kaggle_output/`.

### 2026-12-03 — Fine-tune SciBERT on title and venue

Fine-tune all of SciBERT for 3 epochs on 5 folds, seed 42, on an RTX 3050. Use the same five-label prediction loss and the same OOF acceptance criterion as the SPECTER2 label-distribution run. The blends keep 358 papers.

| Option | venue-matched OOF, sampling seed 42 / 137 | OOF matched on venue and year, sampling seed 42 / 137 |
|---|---:|---:|
| Label 4–5 rerank, Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 |
| Standalone SciBERT | 0.62015 / 0.62147 | 0.62970 / 0.62782 |
| Blend 35% into the selection step | 0.62485 / 0.62571 | 0.63194 / 0.63040 |
| Blend 35% into both selection and ordering | 0.62496 / 0.62594 | 0.63233 / 0.63075 |

The blend of both selection and ordering wins 3/5 held-out folds at each sampling seed, but the mean falls by 0.00117–0.00125 on venue-matched samples. The AUC for `Label > 1` is 0.80329. No submission CSV has been exported. Use `train_class_distribution.py --scibert` to train and `evaluate_grade_distribution.py --candidate-tag scibert` to score. The local report is in `experiments/specter2_aligned/results/scibert_local_output/`.

### 2026-12-03 — Calibrate scores by venue and year

In each fold, use the labels of the fit portion to estimate the gain offset of each `venue × year` group relative to the venue. Subtract the gap already present in the SPECTER2 predictions for validation and test, then shrink by `n / (n + 30)`. Remove DOIs that overlap validation from the fit set. Try adding half or all of the calibration to both the step that selects 358 papers and the ordering.

| Option | venue-matched OOF, sampling seed 42 / 137 | OOF matched on venue and year, sampling seed 42 / 137 |
|---|---:|---:|
| Label 4–5 rerank, Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 |
| Add half of the calibration | 0.62688 / 0.62785 | 0.63355 / 0.63232 |
| Add all of the calibration | 0.62648 / 0.62751 | 0.63343 / 0.63239 |

The half-calibration version gains 0.00067–0.00074 on venue-matched samples, but falls 0.00111–0.00127 on held-out folds, and wins 2/5 folds at each sampling seed. No submission CSV has been exported. Rerun with [`venue_year_calibration.py`](../experiments/specter2_aligned/scripts/venue_year_calibration.py).

### 2026-12-03 — Add bibliographic information from OpenAlex

Look up [OpenAlex](https://help.openalex.org/api/) by the original DOI or by the ID of the record whose abstract was matched, then check the title and year again. 1,497/2,494 train papers and 346/596 test papers were verified. Two LightGBM models on the same 5 folds predict gain; one model also uses page count, reference count, paper type, abstract length, and the citation count recorded through the end of 2025. Use the difference between the two models to try calibrating the SPECTER2 score on papers that have a matched record.

| Option | venue-matched OOF, sampling seed 42 / 137 | OOF matched on venue and year, sampling seed 42 / 137 |
|---|---:|---:|
| Label 4–5 rerank, Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 |
| Blend 35% of the score from the branch that includes OpenAlex | 0.62074 / 0.62125 | 0.62787 / 0.62628 |
| Add 35% of the gap from adding OpenAlex | 0.62556 / 0.62650 | 0.63195 / 0.63062 |
| Add 70% of the gap from adding OpenAlex | 0.62488 / 0.62583 | 0.63117 / 0.62983 |

Gain RMSE on matched papers in the test venues falls from 0.31863 to 0.31482 when OpenAlex is added. All three blends lower the competition score on OOF. No submission CSV has been exported. The report, the snapshot hash, and the fetched records are in `experiments/specter2_aligned/results/openalex_bibliography/`. Run `fetch_openalex_metadata.py` with DOIs and add `--known-works` for IDs already on hand, then run `openalex_bibliography.py`.

### 2026-12-03 — Learn from easily confused title pairs and blend three encoders

Fine-tune all of SPECTER2 on an RTX 3050 with 5 folds, 3 epochs, seed 42. Inside each fold's fit set, pair papers from the same venue whose titles are close under TF-IDF, one paper with label 1 and one paper with label ≥ 3. Add the pair's gain-order comparison loss to the five-label distribution loss. The [Kaggle](https://www.kaggle.com/code/lancheese1906/co3029-specter-hard-pairs) session was still waiting for a GPU when the local results were collected. Also try a uniform average of the label distributions from the hard-pair version, SciBERT, and SPECTER2 with the classification adapter.

| Option | venue-matched OOF, sampling seed 42 / 137 | OOF matched on venue and year, sampling seed 42 / 137 |
|---|---:|---:|
| Label 4–5 rerank, Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 |
| Standalone hard-pair SPECTER2 | 0.62470 / 0.62543 | 0.63085 / 0.62977 |
| Blend 35% hard-pair SPECTER2 into the selection step | 0.62669 / 0.62750 | 0.63222 / 0.63073 |
| Blend 35% hard-pair SPECTER2 into selection and ordering | 0.62686 / 0.62766 | 0.63262 / 0.63115 |
| Standalone average of the three encoders | 0.62602 / 0.62656 | 0.63450 / 0.63313 |
| Blend 35% of the three-encoder average into the selection step | 0.62628 / 0.62709 | 0.63308 / 0.63164 |
| Blend 35% of the three-encoder average into selection and ordering | 0.62664 / 0.62748 | 0.63364 / 0.63218 |

Hard-pair SPECTER2 reaches an AUC for `Label > 1` of 0.80907, the three-encoder average reaches 0.81018, and the current baseline is 0.80785. The hard-pair blend wins 3/5 then 4/5 held-out folds, but the score falls when both venue and year are matched. The three-encoder average rises on the venue-and-year matched check, but the standalone version wins 2/5 held-out folds at each sampling seed. No submission CSV has been exported. Use `train_class_distribution.py --hard-pairs` to train and `evaluate_grade_distribution.py` to score. Local reports are in `hard_pairs_local_output/` and `grade_family_ensemble/`.

### 2026-12-03 — Separate the worthwhile (label 2–5) probability and the conditional gain

On the OOF predictions of the original SPECTER2 and the three new encoders, fit a logistic model for `P(Label > 1)` and a Ridge model for gain on papers with `Label > 1`. Multiply the two predictions to get expected gain. Each calibration model is fit only on the groups in the outer fold that were held out of the encoder training step, and further holds out the title group and DOI of the paper being scored from the calibration step. Also try calibrating the selection step by the worthwhile (label 2–5) probability gap, with a coefficient of 0.5 relative to the gain gap.

| Option | venue-matched OOF, sampling seed 42 / 137 | OOF matched on venue and year, sampling seed 42 / 137 |
|---|---:|---:|
| Label 4–5 rerank, Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 |
| Two standalone heads | 0.62259 / 0.62328 | 0.63052 / 0.62896 |
| Blend 35% of the gain from the two heads | 0.62562 / 0.62627 | 0.63237 / 0.63085 |
| Blend 35% of the gain and calibrate the selection step by probability | 0.62548 / 0.62611 | 0.63178 / 0.63033 |

The gain blend wins 3/5 held-out folds at each sampling seed and the score falls on both sampling checks. No submission CSV has been exported. Rerun with [`hurdle_ensemble.py`](../experiments/specter2_aligned/scripts/hurdle_ensemble.py).

### 2026-12-03 — Venue-reweighted SPECTER2 control on a local GPU

Run all 5 fold pairs with and without reweighting; each run fine-tunes the last two layers for 3 epochs. Use only the test venue mix to compute the weights. Score against the same 358-paper baseline and the same sampling method as the label-distribution training runs.

| Option | venue-matched OOF, sampling seed 42 / 137 | OOF matched on venue and year, sampling seed 42 / 137 |
|---|---:|---:|
| Label 4–5 rerank, Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 |
| Standalone SPECTER2, uniform weights | 0.59780 / 0.59910 | 0.60577 / 0.60466 |
| Standalone SPECTER2, reweighted | 0.59971 / 0.60101 | 0.60679 / 0.60569 |
| Blend 20% of the uniform-weight version into the selection step | 0.62598 / 0.62697 | 0.63314 / 0.63180 |
| Blend 20% of the reweighted version into the selection step | 0.62590 / 0.62686 | 0.63329 / 0.63197 |
| Blend 35% of the reweighted version into selection and ordering | 0.62464 / 0.62567 | 0.63273 / 0.63156 |
| Add only 35% of the gap from reweighting | 0.62649 / 0.62736 | 0.63335 / 0.63210 |

Adding the gap wins 3/5 held-out folds on both sampling seeds. The venue-matched gain is 0.00026–0.00028. No submission CSV has been exported. Use `train_venue_weighted_specter.py` and `evaluate_venue_weighted.py --local-gpu`. The local report is in `venue_weighted_local_gpu/`.

### 2026-12-03 — Blend title, ordinal, hard pairs, and year calibration

Select 358 papers by `60% title + 20% ordinal + 20% hard-pair SPECTER2`. Order within the list by `80% label 4–5 rerank + 20% hard-pair SPECTER2`. Try adding half of the `venue × year` calibration, fit on each fold, to the selection and ordering steps.

| Option | venue-matched OOF, sampling seed 42 / 137 | OOF matched on venue and year, sampling seed 42 / 137 |
|---|---:|---:|
| Label 4–5 rerank, Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 |
| Blend ordinal and hard pairs | 0.62675 / 0.62758 | 0.63276 / 0.63143 |
| Blend ordinal and hard pairs, plus year calibration | **0.62834 / 0.62927** | **0.63425 / 0.63320** |
| Blend ordinal and year calibration | 0.62698 / 0.62785 | 0.63349 / 0.63244 |

With the hard-pair branch at seed 42, the full four-component version gains 0.00213–0.00216 and wins 74.0%–77.8% of the venue-matched samples. The score matched on both venue and year also gains 0.00139–0.00143. This version wins 3/5 then 2/5 held-out folds, below the requirement of 3/5 on each sampling round. No submission CSV has been exported. Rerun with [`ensemble_calibrated_rank.py`](../experiments/specter2_aligned/scripts/ensemble_calibrated_rank.py). The local report is in `ensemble_calibrated_rank/`.

Also try adding 35% of the gain gap between the two SPECTER2 training runs with and without venue reweighting. Venue-matched OOF rises to **0.62878 / 0.62960**, and OOF matched on venue and year rises to **0.63457 / 0.63331**. This version wins 2/5 held-out folds on both rounds. Run `ensemble_calibrated_rank.py --with-venue-delta --report-only` to reproduce the report `ensemble_calibrated_rank_venue/`.

Train an additional seed 123 on all 5 folds with the same hard-pair configuration. Average the label probabilities of seeds 42 and 123 before computing gain. The year-calibrated version reaches **0.62823 / 0.62908** by venue and **0.63448 / 0.63333** by venue and year, and wins 2/5 then 1/5 held-out folds. The version that also includes the venue-reweighting gap reaches **0.62838 / 0.62927** by venue and **0.63440 / 0.63324** by venue and year, and wins 3/5 then 2/5 held-out folds. Neither version has met the acceptance criterion. Run `ensemble_calibrated_rank.py --hard-seeds 42 123 --with-venue-delta` to reproduce the report `ensemble_calibrated_rank_42_123_venue/`.

Check the selection step and the ordering step separately with `--split-adjustments` on the same two training seeds.

| Option | venue-matched OOF, sampling seed 42 / 137 | OOF matched on venue and year, sampling seed 42 / 137 | Held-out fold wins |
|---|---:|---:|---:|
| Year calibration at the selection step | 0.62830 / 0.62906 | 0.63447 / 0.63329 | wins 2/5 and 2/5 folds |
| Year calibration at the ordering step | 0.62611 / 0.62694 | 0.63221 / 0.63104 | wins 4/5 and 4/5 folds |
| Year and venue calibration at the selection step | 0.62836 / 0.62915 | 0.63450 / 0.63327 | wins 2/5 and 3/5 folds |
| Year calibration at selection, venue calibration at ordering | 0.62827 / 0.62906 | 0.63422 / 0.63308 | wins 3/5 and 3/5 folds |

The gain on venue-matched samples is concentrated in the selection step. The last version wins 3/5 folds on both rounds, gaining 0.00205 and 0.00195 on venue-matched samples. No CSV has been exported from this control group. The report is in `ensemble_calibrated_rank_42_123_venue_split/`.

Keep a shared selection step with year and venue calibration, then calibrate only venue at the ordering step. With an order that already blends in the hard-pair branch, venue-matched OOF reaches **0.62832 / 0.62915**, OOF matched on venue and year reaches **0.63424 / 0.63306**, and it wins 2/5 then 3/5 held-out folds. With the label 4–5 order as the base, the scores are **0.62809 / 0.62889** and **0.63401 / 0.63280**, and it wins 2/5 folds on each round. No submission CSV has been exported from this control. The report is in `ensemble_calibrated_rank_42_123_venue_targeted/`.

### 2026-12-03 — Recheck the split calibration of selection and ordering

Fix the version that calibrates year at selection and venue at ordering. Use four new OOF sampling seeds (`2027`, `4021`, `9049`, `12983`) to measure sensitivity to how the lists are split. The four evaluation rounds reuse the OOF labels and the models already trained.

| sampling seed | Baseline venue-matched OOF | Blended version, venue-matched OOF | Δ by venue | Win rate | Δ matched on venue and year |
|---|---:|---:|---:|---:|---:|
| 2027 | 0.62591 | 0.62766 | +0.00175 | 70.0% | +0.00140 |
| 4021 | 0.62749 | 0.62935 | +0.00186 | 70.2% | +0.00171 |
| 9049 | 0.62623 | 0.62771 | +0.00148 | 67.4% | +0.00141 |
| 12983 | 0.62599 | 0.62769 | +0.00170 | 68.8% | +0.00155 |

The score gains about 0.00170 by venue, below the 0.002 level of the confirmation round. Averaged across the splits, three folds are slightly higher, but fold 1 falls by 0.00751 and pulls the mean gap of the five folds below 0. No submission CSV has been exported. Rerun with [`confirm_calibrated_candidate.py`](../experiments/specter2_aligned/scripts/confirm_calibrated_candidate.py); the report is in `calibrated_candidate_confirmation/`.

### 2026-12-03 — Calibrate selection by the worthwhile (label 2–5) rate of each venue and year

Estimate the `P(Label > 1)` gap by venue and year on the fit set. Try using this gap to replace or to supplement the gain gap at the selection step. Keep the ordering of the blend that uses two seeds.

| Option | venue-matched OOF, sampling seed 42 / 137 | OOF matched on venue and year, sampling seed 42 / 137 | Held-out fold wins |
|---|---:|---:|---:|
| Calibrate only by the worthwhile (label 2–5) probability | 0.62680 / 0.62758 | 0.63278 / 0.63158 | wins 2/5 and 3/5 folds |
| Calibrate both gain and probability on the selection step | 0.62826 / 0.62909 | 0.63433 / 0.63323 | wins 3/5 and 2/5 folds |

No submission CSV has been exported. Rerun with [`venue_year_coverage.py`](../experiments/specter2_aligned/scripts/venue_year_coverage.py); the report is in `venue_year_coverage/`.

### 2026-12-03 — Shrink calibration for venue-year groups with uncertain estimates

Besides the factor based on the number of fit papers, multiply the calibration by `d² / (d² + s²)`, where `d` is the remaining gain gap after subtracting the gap already present in the model and `s²` is the estimated variance of that gap. Groups whose gap is small relative to the uncertainty are calibrated less. Blend with the two seeds of the hard-pair branch as above.

| Option | venue-matched OOF, sampling seed 42 / 137 | OOF matched on venue and year, sampling seed 42 / 137 | Held-out fold wins |
|---|---:|---:|---:|
| Year calibration with uncertainty shrinkage at the selection step | 0.62793 / 0.62867 | 0.63392 / 0.63273 | wins 3/5 and 4/5 folds |
| Year calibration with uncertainty shrinkage at selection and ordering | 0.62806 / 0.62883 | 0.63402 / 0.63284 | wins 3/5 and 3/5 folds |

Both options raise the mean score on held-out folds in each sampling round. The second version gains 0.00185 / 0.00172 on venue-matched samples. No submission CSV has been exported under the original acceptance criterion. Rerun with [`venue_year_reliability.py`](../experiments/specter2_aligned/scripts/venue_year_reliability.py); the report is in `venue_year_reliability/`.

### 2026-12-03 — SPECTER2 with one sentence from a verified abstract

Fine-tune all of SPECTER2 on 5 folds, 3 epochs, seed 42. For the 1,642 train papers and 405 test papers whose abstract matches the title at least 0.95, select one sentence of at most 48 words by word overlap with the title and by cues that the sentence states a contribution. During training, an eligible paper uses the input that includes the abstract sentence with probability 55%. At prediction time, save the title score and the abstract score of the same model. For papers with an abstract in the test venues, gain RMSE is 0.25275 with title only and 0.25208 when the abstract sentence is added.

| Option | venue-matched OOF, sampling seed 42 / 137 | OOF matched on venue and year, sampling seed 42 / 137 | Held-out fold wins |
|---|---:|---:|---:|
| Label 4–5 rerank, Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 | — |
| Standalone model, prediction from title only | 0.62265 / 0.62379 | 0.63064 / 0.62989 | wins 1/5 and 2/5 folds |
| Standalone model, with the abstract sentence added | 0.62260 / 0.62320 | 0.63063 / 0.62956 | wins 2/5 and 2/5 folds |
| Blend 20% of the model score with the average of the two inputs | 0.62728 / 0.62806 | 0.63340 / 0.63233 | wins 3/5 and 4/5 folds |
| Add the gain gap from the abstract to the selection step | 0.62836 / 0.62891 | 0.63410 / 0.63267 | wins 4/5 and 4/5 folds |
| Add the gain gap from the abstract to selection and ordering | 0.62840 / 0.62897 | 0.63417 / 0.63273 | wins 3/5 and 4/5 folds |
| Add the gain gap to the year-calibration version with uncertainty shrinkage | 0.62812 / 0.62870 | 0.63407 / 0.63275 | wins 4/5 and 4/5 folds |
| Also add the worthwhile (label 2–5) probability gap to the selection step | 0.62836 / 0.62912 | 0.63440 / 0.63280 | wins 3/5 and 3/5 folds |
| **Also add the probability gap to the year-calibration version with uncertainty shrinkage** | **0.62856 / 0.62919** | **0.63445 / 0.63306** | **wins 3/5 and 4/5 folds** |

The version that meets the acceptance criterion uses the combination of title, ordinal, and the two seeds of the hard-pair branch. The selection step adds year calibration with uncertainty shrinkage and `0.25 × clip(Δgain + 0.5 × ΔP(Label > 1), −0.12, 0.12)` from the abstract. The ordering step adds year calibration, the gap from venue reweighting, and `0.25 × clip(Δgain, −0.12, 0.12)`. Each `Δ` is measured on the same model when the abstract sentence is added. On the two sampling rounds, this version wins 74.2% and 72.0% of the venue-matched samples, and also gains 0.00159 and 0.00129 when both venue and year are matched. It selects 358 papers out of 596 IDs, replacing 10 papers relative to the 0.66879 baseline. The result is OOF on the folds shared across the experiment log.

Train with `train_class_distribution.py --abstract-sentences`, and score and build the CSV with [`compact_abstract_delta.py`](../experiments/specter2_aligned/scripts/compact_abstract_delta.py). Local reports are in `compact_abstract_output/` and `compact_abstract_delta/`. [Validated trial CSV](../submissions/history/aligned_specter_compact_abstract_abstract_utility_reliable_year_top358_trial.csv)

The submitted result, from the group's Kaggle screenshot, is **Public 0.66851**, **0.00028** below the label 4–5 rerank. The label 4–5 rerank still leads Public at **0.66879**. The Private score of the trial submission is not yet available.

### 2026-12-04 — Hybrid Worthwhile and Expected HM results

Hybrid Worthwhile reaches Public **0.66476**, down **0.00403** from the 0.66879 baseline. Expected HM reaches **0.64859**, down **0.02020**. Keep the label 4–5 rerank as the primary submission.

The [hybrid version with 5% DeBERTa](../submissions/history/specter2_hybrid_ww8515_deberta5_sel_top358.csv) has no recorded score yet. Versus Hybrid Worthwhile, this version keeps the first 336 positions and the relative order of the 356 shared papers. Two LICS papers at the end of the list are replaced by two CAV papers. There is no separate OOF result yet for these two hybrid configurations.

### 2026-12-04 — Learn score corrections from paper pairs with different labels

Fit two pairwise logistic heads on the OOF scores of title, ordinal, kernel, SciBERT, and hard-pair SPECTER2, plus metadata. The selection head prefers to learn pairs near the cutoff and penalizes dropping papers with label > 1. The ordering head prefers pairs near the top of the list. The inputs for each fit are produced by base models that held out the same outer fold. Each head further holds out one title group and DOI for scoring.

| Option | venue-matched OOF, sampling seed 42 / 137 | OOF by venue and year, sampling seed 42 / 137 | Held-out fold wins |
|---|---:|---:|---:|
| Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 | — |
| Calibrate the selection step | 0.62653 / 0.62744 | 0.63290 / 0.63125 | wins 2/5 and 2/5 folds |
| Calibrate the ordering step | 0.62609 / 0.62698 | 0.63289 / 0.63177 | wins 3/5 and 4/5 folds |
| Calibrate both steps | 0.62641 / 0.62732 | 0.63294 / 0.63125 | wins 2/5 and 2/5 folds |

No new CSV has been exported. Rerun with [`pairwise_score_correction.py`](../experiments/specter2_aligned/scripts/pairwise_score_correction.py).

### 2026-12-04 — Topic kernel with venue and year interactions

Fit a kernel Ridge that predicts gain and the worthwhile (label 2–5) probability, using BGE + TF-IDF together with a topic kernel from SPECTER2 embeddings with the classification adapter. Let keywords and semantics interact with venue and with closeness of publication year. Each fold uses the labels of the fit portion and removes DOIs that overlap validation.

| Option | venue-matched OOF, sampling seed 42 / 137 | OOF by venue and year, sampling seed 42 / 137 |
|---|---:|---:|
| Standalone interaction kernel | 0.61885 / 0.61958 | 0.62599 / 0.62479 |
| Blend 20% of the kernel into selection and ordering | 0.62477 / 0.62595 | 0.63226 / 0.63073 |
| Add the gap versus the control kernel | 0.62463 / 0.62526 | 0.63126 / 0.63013 |
| Add the gap and calibrate by year | 0.62542 / 0.62606 | 0.63184 / 0.63093 |

All four methods lower mean OOF versus the 0.66879 baseline. No new CSV has been exported. Rerun with [`venue_topic_kernel.py`](../experiments/specter2_aligned/scripts/venue_topic_kernel.py).

### 2026-12-04 — Optimize a list with exactly 358 papers

Keep the reading order predicted by the model and use dynamic programming to select a subsequence. The objective uses position-discounted expected gain and the total probability of worthwhile (label 2–5) papers. The weight between the two components is derived from the derivative of the harmonic mean at the initial list. Check the algorithm by exhaustive search on 45 small cases.

| Option | venue-matched OOF, sampling seed 42 / 137 | OOF by venue and year, sampling seed 42 / 137 | Held-out fold wins |
|---|---:|---:|---:|
| Optimize on the order of the 0.66879 version | 0.62634 / 0.62722 | 0.63275 / 0.63115 | wins 1/5 and 2/5 folds |
| Optimize on the order of the abstract version 0.66851 | 0.62790 / 0.62886 | 0.63409 / 0.63246 | wins 2/5 and 2/5 folds |

The version optimized on the abstract order is below the abstract version itself on both venue-matched OOF rounds. No new CSV has been exported. Rerun with [`optimize_fixed_shortlist.py`](../experiments/specter2_aligned/scripts/optimize_fixed_shortlist.py).

### 2026-12-04 — Calibrate the five-label distribution by venue and year

In each fold, estimate the rate of each label from fit papers in the same venue and year, removing DOIs that overlap validation. Shrink the rates toward the venue base rate to limit the effect of groups with few papers. Use the remaining offset to update the label distribution from the two SPECTER2 branches that learned hard pairs and the abstract sentence. From the calibrated distribution, recompute gain and the worthwhile (label 2–5) probability and blend them into the current abstract version. The rule still selects 358 papers.

| Option | venue-matched OOF, sampling seed 42 / 137 | OOF by venue and year, sampling seed 42 / 137 | Held-out fold wins versus the 0.66879 version |
|---|---:|---:|---:|
| Public baseline 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 | — |
| Abstract baseline, Public 0.66851 | 0.62856 / 0.62919 | 0.63445 / 0.63306 | wins 3/5 and 4/5 folds |
| Blend the calibration into the title and ordinal version | 0.62697 / 0.62775 | 0.63322 / 0.63201 | wins 1/5 and 1/5 folds |
| **Blend the calibration into selection and ordering of the abstract version** | **0.62894 / 0.62969** | **0.63494 / 0.63340** | **wins 4/5 and 3/5 folds** |
| Blend into the selection step of the abstract version | 0.62897 / 0.62970 | 0.63492 / 0.63339 | wins 4/5 and 4/5 folds |

The version that calibrates both selection and ordering is the highest on samples matched on venue and year at the same time, in the two initial OOF rounds. That version is fixed so three more venue-matched OOF sampling rounds can be scored.

| sampling seed | Δ versus the 0.66879 version | Δ versus the abstract version 0.66851 | Held-out fold wins versus the 0.66879 version |
|---|---:|---:|---:|
| 104729 | +0.00232 | +0.00034 | wins 4/5 folds |
| 130363 | +0.00255 | +0.00042 | wins 4/5 folds |
| 174001 | +0.00227 | +0.00054 | wins 3/5 folds |

These three rounds resplit the same OOF data. Versus the 0.66879 version, the CSV replaces 11 of the 358 selected papers. Versus the abstract version, the CSV replaces 3 papers. Submission `59344759` on 2026-12-04 reached **Public 0.66640**, down **0.00239** from the primary submission and **0.00211** from the abstract version. The Private score is not yet available. Keep the primary submission at 0.66879. Rerun with [`calibrate_grade_priors.py`](../experiments/specter2_aligned/scripts/calibrate_grade_priors.py) and `--confirm`. [Submitted CSV](../submissions/history/aligned_specter_grade_prior_grade_prior_ensemble_top358_trial.csv)

### 2026-12-04 — Fine-tune SPECTER2 to learn order within groups of papers

Fine-tune the full encoder on an RTX 3050, 5 folds, 3 epochs, seed 42. Add a batch ranking loss to the five-label prediction loss. Epochs 1 and 3 prefer to place papers from the same venue in each batch; epoch 2 mixes venues. The ranking target uses gain and the worthwhile (label 2–5) label.

| Option | venue-matched OOF, sampling seed 42 / 137 | OOF by venue and year, sampling seed 42 / 137 | Held-out fold wins versus the 0.66879 version |
|---|---:|---:|---:|
| Standalone listwise branch | 0.62317 / 0.62393 | 0.62947 / 0.62838 | wins 0/5 and 2/5 folds |
| Blend 35% listwise into the title version | 0.62670 / 0.62745 | 0.63314 / 0.63195 | wins 3/5 and 3/5 folds |
| Blend 20% into selection and ordering of the abstract version | 0.62799 / 0.62876 | 0.63383 / 0.63236 | wins 4/5 and 4/5 folds |
| Blend 20% only into the selection step of the abstract version | 0.62787 / 0.62865 | 0.63356 / 0.63207 | wins 4/5 and 4/5 folds |

The two listwise blends with the abstract win many folds, but venue-matched OOF is below the original abstract version on both rounds. No new CSV has been exported. Train with `train_class_distribution.py --listwise` and score with [`evaluate_listwise.py`](../experiments/specter2_aligned/scripts/evaluate_listwise.py).

### 2026-12-04 — Compare same-venue Hybrid RankNet and Qwen3B QLoRA

Hybrid compares three title training runs with the same 5 folds, seed 42, 2 epochs, and an effective batch of 16. The control version keeps the DOI prefix and RankNet on every pair in the batch. The second version removes the DOI prefix from the input and computes RankNet only on same-venue pairs. The third version adds a weight of 0.35 for ICLP papers in the loss. All three runs still use the DOI to filter overlaps with the validation fold. Each run is scored with pure gain and with the selection rule 85% gain rank + 15% worthwhile (label 2–5) probability rank, and still orders by gain. Train with [`train_hybrid_venue_oof.py`](../experiments/specter2_aligned/scripts/train_hybrid_venue_oof.py).

| Hybrid configuration | Pure gain, venue-matched OOF, sampling seed 42 / 137 | Select 85/15, venue-matched OOF, sampling seed 42 / 137 | Select 85/15, OOF matched on venue and year, sampling seed 42 / 137 |
|---|---:|---:|---:|
| Control: DOI prefix and RankNet on every pair | 0.61642 / 0.61706 | 0.61461 / 0.61545 | 0.62193 / 0.62073 |
| Drop the DOI prefix, same-venue RankNet | 0.61360 / 0.61415 | 0.61274 / 0.61348 | 0.61900 / 0.61797 |
| Drop the DOI prefix, same-venue RankNet, ICLP weight 0.35 | 0.61338 / 0.61390 | 0.61523 / 0.61586 | 0.62148 / 0.62001 |

Under 85/15, down-weighting ICLP improves 0.00249 / 0.00238 versus the same-venue version with uniform weights. The full configuration is still about 0.01098 / 0.01124 below the Public baseline 0.66879 on venue-matched OOF. The control's pure gain is also higher than the best 85/15 version. All three configurations have finished 15 fit runs. No submission CSV has been exported from the Hybrid direction. The two changes, dropping the DOI prefix and modifying RankNet, were checked together, so there is no separate result for each change yet.

On pairs with different labels in the same venue and the same fold, the version that drops the DOI prefix and modifies RankNet orders fewer pairs correctly than the control at all four test venues. Down-weighting ICLP moves CAV from 75.68% to 76.42% (control 76.29%), while LICS reaches 75.49% compared with 76.02% for the control. This check uses gain before the 85/15 rule is applied.

Qwen2.5-3B uses 4-bit QLoRA and a 5-label classification head. The two inputs are title/venue/year and that same input plus the three nearest labeled papers. Retrieve only from outer-train, filtering duplicate IDs, normalized titles, and DOIs. Also compare standalone kNN and a 20% gain blend with SPECTER2. [Qwen notebook on Kaggle](https://www.kaggle.com/code/lancheese1906/co3029-qwen3b-retrieval-oof)

The kNN control has finished all five folds. Venue-matched OOF reaches **0.54973 / 0.55103** standalone, and **0.62465 / 0.62580** when 20% is blended with SPECTER2 0.66879. The kNN blend is **0.00156 / 0.00130** below the baseline. This is the kNN result inside the retrieval control set.

Try local QLoRA on an RTX 3050 4 GB. Batch 2 passed the smoke test but took about ten minutes to train one title run; before exporting predictions, the physical batch was raised to 4 while the effective batch stayed 16. A trial paper with a maximum length of 192 tokens uses about 3.64 GiB of CUDA memory. The local version uses one epoch and the same seed for both inputs in each fold.

| Option | OOF on 400 papers in test venues inside fold 1 | AUC `Label > 1` |
|---|---:|---:|
| SPECTER2 0.66879 | 0.62458 | — |
| SPECTER2 with label-distribution calibration | 0.63141 | — |
| Standalone kNN | 0.56233 | 0.67673 |
| Standalone Qwen title | 0.41511 | 0.48710 |
| Standalone Qwen with three neighbors | 0.48847 | 0.60867 |
| Blend 20% Qwen title with SPECTER2 0.66879 | 0.62270 | — |
| Blend 20% Qwen with neighbors with SPECTER2 0.66879 | 0.62240 | — |

The question of whether retrieval helps is checked directly on the same fold: Qwen with neighbors is better than standalone Qwen title, but lower than kNN. Neither blend has improved the baseline yet. This table scores fold 1 only. The local report is in `qwen_full_local/fold_diagnostics.csv`. The shared scoring code is [`evaluate_hybrid_and_qwen.py`](../experiments/specter2_aligned/scripts/evaluate_hybrid_and_qwen.py).

On 500 venue-matched samples drawn inside fold 1 and scored on two halves, blending 20% Qwen title into the label-distribution calibration baseline falls by **0.00276** and wins **92/500** samples. Blending 20% Qwen with neighbors falls by **0.00089** and wins **198/500** samples. This is a sensitivity check when the same fold is resplit; the underlying data still come from only one fold. The local report is in `qwen_full_local/fold1_paired_venue.csv`.

After fold 2 is available, pool the OOF predictions of the two folds and draw 500 venue-matched samples for each sampling seed 713 and 967. Select the list on all 596 papers of each sample, score the two halves, and take the mean.

| Option | Two-fold venue-matched OOF, sampling seed 713 / 967 |
|---|---:|
| SPECTER2 0.66879 | 0.62630 / 0.62582 |
| SPECTER2 with label-distribution calibration | 0.62952 / 0.62898 |
| Standalone kNN | 0.55687 / 0.55648 |
| Standalone Qwen title | 0.40984 / 0.41018 |
| Standalone Qwen with neighbors | 0.47335 / 0.47294 |
| Blend 20% Qwen title into the 0.66879 version | 0.62443 / 0.62403 |
| Blend 20% Qwen with neighbors into the 0.66879 version | 0.62433 / 0.62376 |
| Blend 20% Qwen title into the label-distribution calibration version | 0.62958 / 0.62902 |
| Blend 20% Qwen with neighbors into the label-distribution calibration version | 0.62894 / 0.62856 |

The blend of Qwen title and the label-distribution calibration baseline is nearly tied, delta +0.00006 / +0.00004, and wins 234/500 then 238/500 samples. The blend with neighbors falls by 0.00058 / 0.00042. This is the sampling result from two folds. The local report is in `qwen_full_local/fold12_paired_venue.csv`.

The first Kaggle session failed before training because `bitsandbytes==0.46.1` lacks a CUDA 13.0 binary for the new runtime. The notebook has been updated to `bitsandbytes==0.49.0` and checks NF4 directly on CUDA before loading the model. The retry session uses two T4s for the two inputs on fold 3; training had started, and it then reported `CANCEL_ACKNOWLEDGED` before exporting all predictions. The Qwen scores in the tables come from the local session. The local notebook keeps the full five-fold configuration. [Kaggle](https://www.kaggle.com/code/lancheese1906/co3029-qwen3b-retrieval-oof)

The Qwen experiment is stopped at the pilot, by the group's choice. The first two folds have full predictions for both branches, while fold 3 has predictions only for the title branch. The comparison conclusion uses the first two folds. Hybrid has been scored on all five folds. Neither trial direction has given an OOF gain large enough to export a new CSV, and neither has a Kaggle Public or Private score yet.

See the [Hybrid scores across 5 folds](../experiments/specter2_aligned/results/hybrid_venue_output/paired_comparisons.csv) and the [Qwen pilot summary table](../experiments/specter2_aligned/results/qwen_full_local/fold12_paired_venue.csv).

### 2026-12-04 — SPECTER2 Hybrid, SciNCL, DeBERTa-v3-base, and the worthwhile blend

The experiment uses the same 5 BGE folds, 3 seeds `(42, 123, 456)`, and a fixed 3 epochs, via [`scripts/train_aligned_oof_specter_hybrid.py`](../experiments/specter2_aligned/scripts/train_aligned_oof_specter_hybrid.py). The loss is changed to `MSE + 0.2·BCE + 0.1·RankNet` (batch 16), `[CLS] + MeanPool` is concatenated (1,536 dimensions), Multi-Sample Dropout uses 5 branches (`0.1`–`0.5`), and `DOI prefix` is added to the input string.

| Option (top 358, venue-matched, sampling seed 42 / 137) | OOF `venue_matched` | OOF `unstratified` | Held-out fold wins | Notes |
|---|---:|---:|---:|---|
| Original title baseline (`0.66859`) | 0.62612 / — | 0.63259 / — | — | Comparison baseline |
| SPECTER2 Hybrid `raw_gain` (`title`) | 0.62729 / 0.62828 | 0.63410 / 0.63402 | — | Beats the baseline on 15/15 metrics |
| **SPECTER2 Hybrid + `worthwhile 85/15`** (`title`) | **0.62810 / 0.62893** | **0.63476 / 0.63481** | **wins 4/5 folds** | Select `85% rank(gain) + 15% rank(P(Label>1))`, order by `raw_gain`. Submitted at **Public 0.66476** |
| `malteos/scincl` Hybrid (`title`) | 0.62155 / — | 0.62806 / — | — | Blends of 5–50% do not win clearly |
| `microsoft/deberta-v3-base` Hybrid (LLRD 0.9, FP32) | 0.58566 / — | 0.59250 / — | — | Weak standalone; blending 5% into the selection step reaches 0.62887 / 0.62960 (wins 2/5 folds) |

Score with [`scripts/evaluate_hybrid_aux.py`](../experiments/audits_h1_h2_h3/scripts/evaluate_hybrid_aux.py) and [`scripts/evaluate_blend.py`](../experiments/lexical_and_stacking/scripts/evaluate_blend.py). The `abstract_multiseed` branch remains below `title_multiseed` on both SPECTER2 (`0.62252`) and SciNCL (`0.61397`). Note that the `DOI prefix` `10.24963` rate falls from 18.5% (train, test venues) to 9.9% (test).

### 2026-12-05 — Audit A1–A5 and proceedings-structure calibration (H1)

Run the diagnostic check [`scripts/audit_a1_a5.py`](../experiments/audits_h1_h2_h3/scripts/audit_a1_a5.py) on `SPECTER2 Hybrid` OOF (`aligned_specter_hybrid_oof_results.zip`) to find bottlenecks outside the title text:

- **A1 (Missed worthwhile papers in `CAV ∪ LICS`):** 64.7% of positive papers missed outside the top 60% are `Label 2` (29.8% `Label 3`, 5.5% `Label 4`, 0% `Label 5`). Pairwise AUC: `1 vs 4–5 = 0.9342`, `1 vs 3 = 0.7868`, `1 vs 2 = 0.6909`, `1 vs >1 = 0.7860` (the 1–2 boundary still has signal).
- **A3 (Proceedings structure — new signal):** The residual (`Label - SPECTER2`) in `CAV ∪ LICS` has **`vol_icc = 0.0564`** by DOI volume code (above the `0.02` threshold) and adjacent-`id` lag-1 autocorrelation **`r = +0.0773` (`p = 0.008`)**.
- **A4 (Keywords in `CAV ∪ LICS`):** 7 clusters have `|z| > 3.0` (`p = 0.0`): the strong positive group includes *probabilistic (+4.28), learning (+3.48), neural (+3.31), networks (+3.20), logic (+3.04)*; the negative group includes *computer (-3.36), quantum (-3.04), homotopy (-2.13), smt (-2.11)*.
- **A5 (External coverage):** 69.3% of test papers have an author who appeared in train; 68.1% of `CAV ∪ LICS` papers in the test set have a valid `10.xxxx` DOI (eligible for OpenAlex lookup).

From the A3 result, [`scripts/probe_h1_proceedings.py`](../experiments/audits_h1_h2_h3/scripts/probe_h1_proceedings.py) adds a proceedings-residual adjustment (`0.5 × vol_shrunk_res + 0.5 × id_nbr_w3_res` inside the window `id ±3`, fit entirely on `outer-train` after removing validation, duplicate titles, and duplicate DOIs):

| Option (`h1_direct_on_ww`, top 358) | OOF `venue_matched` (sampling seed 42 / 137) | Win rate (`win%`) | OOF `unstratified` | Held-out fold wins |
|---|---:|---:|---:|---:|
| H1 on top of the original `SPECTER2` (`0.66859`) | **0.62869** / — (`+0.00239`) | 77.8% | 0.63575 (83.0%) | wins 3/5 folds (`h1_direct_on_base` **4/5**, 0.63587) |
| **H1 on top of `SPECTER2 Hybrid`** | **0.63129 / 0.63199** (`+0.00319 / +0.00306`) | **83.2% / 82.0%** | **0.63723 / 0.63757** | wins 3/5 folds (`h1_direct_on_base` **4/5**, 0.63670) |

- **H1 decision:** OOF rises sharply, but Public falls to **0.66242** (`-0.00637` versus `0.66879`) because of dependence on the `id` numbering and `DOI volume` structure specific to the train set → **stop the H1 direction**.

### 2026-12-05 — Experiment H2 (Frozen LLM), H3 (OpenAlex Coupling), and the anti-overfit audit

Check two directions that add clean metadata outside `id`/`DOI prefix`, on the same 5 aligned folds, blending by default on top of clean `SPECTER2 title_multiseed` (`Public 0.66859`: OOF `venue_matched` `0.62612 / 0.62702`, `unstratified` `0.63259 / 0.63306`, `outer_fold` `0.63100`):

- **H3 — OpenAlex Bibliographic Coupling** ([`scripts/run_h3_openalex_coupling.py`](../experiments/audits_h1_h2_h3/scripts/run_h3_openalex_coupling.py), `experiments/audits_h1_h2_h3/results/h3_openalex/summary.csv` (only on the machine that ran the trial, not in the repo)):
  - Fetch `1,813` DOI records from OpenAlex (`11,032` `ref`/`rel`/`topic` tokens); coverage of `>= 8` refs in `CAV ∪ LICS` reaches **64.9%** (`Train = 57.3%`, `Test = 59.6%`).
  - Use `TruncatedSVD(128)` + a cosine kernel on the per-venue residual in outer-train. The **partial Spearman** with the SPECTER2 residual in `CAV ∪ LICS` (`n = 817`) reaches only **`-0.0056`**.
  - `h3_rank_blend_95_5` is only slightly higher on `venue_matched` (`0.62639 / 0.62734`, `+0.00028 / +0.00032`), but it falls on `unstratified` (`0.63251 / 0.63301`, `-0.00009 / -0.00005`) and loses **`4/5` outer folds** (`1/5` wins, `0.63063`, `-0.00038`); every weight `>= 10%` falls. **Decision:** Stop H3, do not export a CSV.

- **H2 — Frozen LLM (`Qwen3-Embedding-4B` + 8 genre logits `Qwen2.5-7B-Instruct`)** ([`notebooks/extract_h2_qwen_embedding_kaggle.ipynb`](../experiments/specter2_aligned/notebooks/other_encoders/extract_h2_qwen_embedding_kaggle.ipynb), [`scripts/evaluate_h2_frozen_llm.py`](../experiments/audits_h1_h2_h3/scripts/evaluate_h2_frozen_llm.py), `experiments/audits_h1_h2_h3/results/h2_frozen_llm_eval_seed42/summary.csv` (only on the machine that ran the trial, not in the repo), `experiments/audits_h1_h2_h3/results/h2_frozen_llm_eval/summary.csv` (only on the machine that ran the trial, not in the repo)):
  - Extract frozen embeddings on the string `Title | Venue | Year | Authors`, then fit `PCA(256) + RidgeCV / LogisticRegression` inside each outer fold. The branches that use the 8 genre logits (`h2_genre_stack`: `-0.00238 / -0.00211`; `blend_sp85_h2emb10_genre5`: `+0.00122 / +0.00126`, `2/5` folds) are all worse than using the embedding alone.

| H2 option (top 358, `pca256`, sampling seed 42 / 137) | `venue_matched` (win%) | `unstratified` (win%) | `outer_fold` (wins) | Notes |
|---|---:|---:|---:|---|
| `blend_sp80_h2emb20` (80% SP + 20% H2) | `0.62765 / 0.62868` (67.2% / 69.2%) | `0.63427 / 0.63471` | `0.63274` (**4/5**) | Raises mainly `relevance` |
| `blend_sp85_h2emb15` (85% SP + 15% H2) | `0.62792 / 0.62884` (71.8% / 74.2%) | `0.63407 / 0.63453` | `0.63247` (3/5) | Raises both `relevance` and `coverage` |
| `sel_sp80_h2worth10_spworth10_ord_sp` | `0.62816 / 0.62908` (76.4% / 76.6%) | `0.63449 / 0.63497` | `0.63307` (3/5) | Pushes `coverage` with `P(Label > 1)` |

- **Anti-overfit audit of H2 ([`scripts/audit_h2_generalization.py`](../experiments/audits_h1_h2_h3/scripts/audit_h2_generalization.py), `experiments/audits_h1_h2_h3/results/h2_generalization_audit/report.json` (only on the machine that ran the trial, not in the repo), `experiments/audits_h1_h2_h3/results/h2_generalization_audit/pca_sweep.csv` (only on the machine that ran the trial, not in the repo)) — Warning: the group does NOT follow this direction:**
  1. **Adversarial Validation (`Train` test-venues vs `Test.csv`):** **`adv_auc_pca64 = 0.6654`**, **`adv_auc_pca256 = 0.7607`** (above the `<= 0.65` threshold). Because the prompt contains `Venue | Year | Authors`, the higher PCA dimensions separate Train and Test very strongly instead of carrying only shared scientific semantics.
  2. **Removing `(Venue × Year)` & Forward Holdout (`<= 2019` fit → `> 2019` test):**
     - Inside each fixed `(venue, year)` group (`n = 1,261`, `27,927` `CAV ∪ LICS` pairs): `Spearman(H2, sp_residual)` is negative (**`-0.0218`** at `pca128`, **`-0.0416`** at `pca256`); pairwise accuracy at `pca256` falls from `0.77939` to **`0.77771` (`-0.00168`)**.
     - When predicting into a new year (`> 2019`, `n = 743`): `Spearman(H2, sp_residual) = -0.0475`, **`blend_80_20` falls by `-0.00432`** (`0.56257` vs `0.56689`), and `ord_only_80_20` also falls slightly (`0.56654`).
  3. **Lowering PCA capacity (`256 → 64`):** Dropping to `pca64` makes `blend_85_15` lose half of its gain (`+0.00087 / +0.00095`), and `outer_fold` is only `2/5–3/5`. Even the mode that keeps the same 358 papers (`ord_only_85_15`) is still slightly negative on the forward holdout.
  4. **Diff `Test.csv` vs `0.66879`:** `80/20` changes 9/358 papers and mistakenly displaces some CAV research papers (*PrIC3*, *An SMT Solver...*, *Synthesizing Reactive Systems...*) in order to take papers that match train keywords (*Learning*) and the `cav 2019` cluster.
  - **Conclusion:** As with `H1 (0.66242)`, `grade_prior (0.66640)`, and `Hybrid ww (0.66476)`, H2's OOF gain comes from the 5-fold split mixing papers from the same year/authors into train, and it does not generalize inside `(venue, year)` or into a new year. **Do not submit H2, in order to protect the Private LB; keep [`aligned_specter_upper_tail_rerank_top358_trial.csv`](../submissions/final/aligned_specter_upper_tail_rerank_top358_trial.csv) (`Public 0.66879`).**

### Artifacts and how to update the experiment log

- `aligned_specter_oof_results.zip` is the T4 GPU result of 30 training runs, 15 title runs and 15 runs with abstracts. It has predictions on 2,494 OOF papers, 596 test papers, and a separate test score for each fold. To reproduce the 0.66859 CSV, average `raw_gain` by ID from `test_fold_raw_title_multiseed.csv`, sort descending by gain, break ties by string ID, assign priority from 358 down to 1 for the first 358 papers and 0 for the rest. Read the per-fold scores to avoid order errors from rounding in the averaged CSV.
- The [Kaggle TPU](https://www.kaggle.com/code/lancheese1906/co3029-aligned-specter-tpu) variant was created but did not run successfully according to the group's notes. There is no TPU score.
- Local reports are under `results/experiments/aligned_specter_ensemble/`. The main files are `summary.csv`, `submission_policy_summary.csv`, `submission_venue_matched_samples.csv`, `abstract_subset_scores.csv`, `abstract_gated_comparison.csv`, `<experiment-name>/summary.csv`, and the logs of [ordinal](https://www.kaggle.com/code/lancheese1906/co3029-specter-ordinal-oof) or [DeBERTa](https://www.kaggle.com/code/lancheese1906/co3029-deberta-pairwise).
- When adding a trial, record the date, the model and input, fold/seed/epoch, how papers are selected and ordered, the OOF score with the comparison baseline, Public/Private if available, the CSV or notebook name, and the decision after the experiment. Also record failed runs, runs whose score fell, and runs not yet submitted. Use `Not yet recorded` for scores that are not yet available.

## How to run and check

Run from the repo root. CSV checks and OOF evaluation do not need a GPU:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/validate_submission.py --submission submissions/final/specter2_priority.csv --test data/Test.csv
.\.venv\Scripts\python.exe scripts/evaluate.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`evaluate.py` reads saved OOF and the threshold of the best run; it does not train or search for a new threshold. Results are in [`reports/evaluation/`](../experiments/specter2_first_runs/results/evaluation): per-fold scores, mean/standard deviation, venue analysis, label analysis, and error examples.

To rerun the historical SPECTER2 version 0.65576 on Colab, open [`notebooks/test/train_specter2_priority_colab.ipynb`](../experiments/specter2_first_runs/notebooks/train_specter2_priority_v1_colab.ipynb), select a T4 GPU, and run the whole notebook. This version includes the source code and the data. See the fold-alignment section below to rerun the method of the 0.66859 version.

To run from a checkout with a CUDA kernel/environment that has a suitable PyTorch:

```powershell
python -m pip install "transformers>=4.41,<5"
python scripts/train_specter2.py --threshold 0.25 --output submissions/candidates/specter2_priority.csv
```

[`notebooks/test/train_specter2_priority.ipynb`](../experiments/specter2_first_runs/notebooks/train_specter2_priority_v1.ipynb) is the notebook that runs from a checkout. Install PyTorch CUDA for the machine's environment; `requirements.txt` does not install PyTorch by itself. CPU is supported, but fine-tuning will be slow. The train command writes a new candidate and may overwrite OOF in `results/`; use a separate checkout while developing. CSVs in `submissions/final/` are not overwritten by the command above.

### Three-model rank-blend candidate

This earlier exploratory blend combines the retained SPECTER2, BGE/lexical,
and stacked Ridge prediction CSVs. Since their raw priority scales differ, the
script converts each model's scores to percentile ranks, blends them with
weights `0.75 / 0.20 / 0.05`, and keeps the top 333 papers (the same shortlist
size as the retained SPECTER2 submission):

```powershell
.\.venv\Scripts\python.exe scripts\ensemble_submission.py
```

The result is written to
`submissions/candidates/rank_blend_specter2_75_bge20_stack5_top333.csv`.
This is a candidate, not the held/final submission. OOF predictions for the
BGE and stacked Ridge branches are not retained, so these weights and shortlist
size are a cautious experiment rather than a validation-optimized choice.

An earlier trial combines 90% of the preceding rank blend with 10% of the BGE/lexical rank:

```powershell
.\.venv\Scripts\python.exe scripts\ensemble_submission.py `
  --inputs submissions\candidates\rank_blend_top_candidate_80_abstract20_top333.csv submissions\submitted\bge_lexical_nested_v2.csv `
  --weights 0.9 0.1 --top-k 333 `
  --output submissions\candidates\rank_blend_best90_bge10_top333.csv
```

The Public score for this specific CSV has yet to be confirmed in the experiment log.

An additional blend can use any two or more available prediction files, with
one weight per file. For example, combine the latest higher-scoring candidate
with the available abstract candidate:

```powershell
.\.venv\Scripts\python.exe scripts\ensemble_submission.py `
  --inputs submissions\candidates\rank_blend_specter2_75_bge20_stack5_top333.csv C:\Users\ASUS\Downloads\submission_abstract_multiseed_v3.csv `
  --weights 0.8 0.2 --top-k 333 `
  --output submissions\candidates\rank_blend_top_candidate_80_abstract20_top333.csv
```

### Leakage-controlled two-head meta-stack experiment

Run the grouped OOF meta-stack using the archived BGE predictions in Downloads:

```powershell
.\.venv\Scripts\python.exe scripts\train_oof_meta_stack.py
```

This fits a worthwhile-paper classifier and a conditional-gain regressor on
BGE/lexical OOF features, then evaluates the meta-model using grouped splits
inside each BGE outer fold. It writes
`submissions/candidates/two_head_meta_stack_top333.csv` and OOF diagnostics to
`experiments/lexical_and_stacking/results/two_head_meta_stack/`. The command also reads the archived
abstract run when available to report its coverage/fold alignment.

On the current 500 paired resamples of 298 test-venue OOF papers, the two-head
stack averaged **0.61718**, versus **0.61883** for a fixed-fraction BGE rank
baseline and **0.61625** for BGE's nested policy. The paired difference versus
the BGE rank baseline was **−0.00165** (5th–95th percentiles: −0.01234 to
0.00824), so this experiment does **not** show a robust improvement and its
candidate remains an archived experiment. The current main submission and its Public score are listed above.

SPECTER2 was excluded from this strict meta-validation: its saved OOF epoch and
threshold were selected using the corresponding validation labels. The
abstract model was also excluded because its OOF folds differ from BGE's and
aligned nested base predictions were not retained. The archived abstract file
contains abstracts of at least 100 characters for 2,064/3,090 papers (66.8%).
These limitations are recorded in the experiment manifest.

### Prepare SPECTER2/abstract OOF on the same BGE folds

The new pipeline builds separate raw OOF for the two branches `title_multiseed` and `abstract_multiseed`. Both use the same 5 BGE `StratifiedGroupKFold` folds, the same three seeds, and a fixed three epochs; there is no early stop and no threshold selected from validation labels. Fold reproduction is pinned at `scikit-learn==1.6.1` because a newer version splits the BGE folds differently; the script checks fold by fold before training. The model has two heads: it predicts gain `(Label - 1) / 4` and the probability `Label > 1`. The gain score is kept raw, with no clipping and no conversion into a submission. An abstract is used only when `status=matched` and it has at least 100 characters; coverage and title-similarity are written into the manifest for checking.

Build the input bundle from the result archives currently on hand:

```powershell
.\.venv\Scripts\python.exe scripts\package_aligned_oof_inputs.py
```

Then open [`notebooks/train_aligned_oof_specter_colab.ipynb`](../experiments/specter2_aligned/notebooks/core/train_aligned_oof_specter_colab.ipynb) on a Colab instance with a GPU, upload `experiments/specter2_aligned/results/aligned_specter_gpu_input.zip`, run the notebook, and download `aligned_specter_oof_results.zip`. The notebook checks fold IDs and abstract IDs before downloading the model and training. You can run `scripts\train_aligned_oof_specter.py --validate-only` once the bundle is unzipped, and pass `--abstract-matches` together with `--bge-folds` pointing at the files in the bundle.

Versions already prepared for a GPU run:

- [Colab ready](../experiments/specter2_aligned/notebooks/core/train_aligned_oof_specter_colab_ready.ipynb), with the full ZIP embedded and the SHA-256 checked: [open on Colab](https://colab.research.google.com/drive/1Zx41-Z4iqLjLZvyPzEBO9DrKnPcWRGTQ).
- [Kaggle notebook](../experiments/specter2_aligned/notebooks/core/train_aligned_oof_specter_kaggle.ipynb): [private Kaggle session](https://www.kaggle.com/code/lancheese1906/co3029-aligned-specter-oof), using the [private input dataset](https://www.kaggle.com/datasets/lancheese1906/co3029-aligned-specter-gpu-input). Kaggle is configured with a T4 GPU and Internet; the code currently uses one CUDA GPU.
- [Exact input ZIP](../experiments/specter2_aligned/results/aligned_specter_gpu_input.zip), SHA-256 `481ecb5ca0131afea386173eee2a773259826c0713db9ce64b0c9529f0cd124a`. The `.bundle` file in the Kaggle dataset has the same bytes as the ZIP; only the extension is changed to avoid automatic unzipping on upload.

The Kaggle dataset and notebook require permission from the owning account. If you run under a different account, create a separate dataset from the ZIP in the repo and change the dataset source to match. The package runs 30 model fits; download `aligned_specter_oof_results.zip` after it finishes for the meta-stack/ensemble step. This raw OOF result package is not a submission CSV.

The results include `folds.csv`, `oof_*.csv`, `test_raw_*.csv` (the mean of 5 folds), `test_fold_raw_*.csv` (keeps the score of each fold), `training_history.csv`, and `manifest.json`. The title branch of the GPU run produced the Public 0.66859 version. Experiments on the same folds, including abstract, ordinal, and DeBERTa pairwise, are recorded in the experiment log above.

**Reproduction limit:** The original ZIP does not store the trained checkpoint, the raw test scores before the threshold, the Hugging Face model commit, or the list of Colab package versions. The method can be rerun, but it is not guaranteed to produce a byte-identical CSV. Use the kept CSV if the exact submitted artifact is required.

### Historical SPECTER2 method (Public 0.65576)

- Encoder `allenai/specter2_base` + a regression head on CLS; fine-tune with MSE and target `(Label - 1) / 4`.
- The input is the provided title, venue, year, and authors; there is no extra abstract. DOI is not used in this model.
- 5-fold `StratifiedGroupKFold`, seed 42, grouped by normalized title. Empty titles get their own group by ID.
- Batch size 2, gradient accumulation 8, max length 128, learning rate 2e-5, at most 3 epochs, mixed precision, and gradient checkpointing.
- Best epoch of each fold: `[3, 1, 3, 3, 3]`; the final model trains on all the data for 3 epochs. Scores are clipped to `[0,1]`; below 0.25, priority is set to 0.
- Regression is a substantive method that belongs to the course content.

### Metric and evidence on hand

According to the Evaluation section that was provided: gain = `(Label - 1) / 4`, position weight = `1 / log2(rank + 1)`. Relevance is the weighted mean gain; coverage is the recall of papers with `Label > 1`; the score is the harmonic mean of the two components. Priority 0 drops a paper, a positive priority selects a paper; ties are broken by string ID. Do not turn priority into labels 1–5, and do not add a title-diversity penalty. The sentence about title similarity in the Overview conflicts with the detailed Evaluation definition.

| SPECTER2 OOF scope | Mean score | Relevance | Coverage |
|---|---:|---:|---:|
| All validation | 0.64469 | 0.52998 | 0.82792 |
| Only venues that appear in the test set | 0.62014 | 0.51103 | 0.79529 |

The standard deviation of the score across the 5 folds is 0.01483 and 0.01677 respectively. **This is exploratory OOF**: validation labels took part in selecting the epoch and the threshold. Do not treat it as an unbiased estimate, and do not compare it on equal footing with BGE's nested validation (0.61273).

Train contains ICLP, but the test set does not. CAV and LICS account for 408/596 test papers. Filtering by venue alone does not exactly reproduce the venue mix or the Public/Private split. Train and test share 3 normalized DOIs: group by both DOI and title before a new experiment; do not copy labels on your own. The loader repairs the structure of 485 test CSV rows using a venue/year anchor; it does not repair labels.

### Primary files and hand-over

- `scripts/train_specter2.py`: the historical SPECTER2 pipeline. After cleanup, only the import of the title-normalization function was changed to `src/data/text.py`; the function body and the training logic are unchanged. The manifest stores the hash of the original code and of the current code separately.
- `scripts/train_aligned_oof_specter.py`: the pipeline that builds OOF and test scores for the multi-seed title version that reached 0.66859 and for the abstract branch that runs on the same folds.
- `scripts/evaluate.py`: reanalyze the OOF evidence that was kept.
- `scripts/validate_submission.py`, `src/metrics.py`, `src/data/data.py`: check the format, the metric, and the loader.
- `results/metrics/specter2_run.json`, `results/predictions/specter2_oof.csv`, `results/tables/specter2_cv_threshold_sweep.csv`: original artifacts that are kept and that Git is allowed to track.
- `src/data/text.py`: the title-normalization function used to build groups, split out of the old baseline training script.
- The Colab bundle from the cleanup contains the historical SPECTER2 pipeline and the dependencies it needs. Newer notebooks are in `notebooks/`, and the Kaggle path of each run is in the experiment log.

Read [`reports/HANDOFF.md`](handoffs/2026-12-05_handoff.md) before further development: it cross-checks the previous group's report, points out the current weaknesses, and has a requirements passage that can be passed on verbatim to the next person. The cleanup applies to the repo; the source ZIPs in Downloads and the notebooks that were uploaded to Drive remain independent saved copies.

## 2026-12-07 — Compare label objectives and shortlist submissions

The control, ranked-probability, and coverage-hurdle objectives were compared with the same five title-grouped folds, seed 42, and a fixed shortlist of 358 papers. A broader paired OOF evaluation then selected the three submission candidates below. Positive deltas are relative to the upper-tail submission (Public 0.66879).

| Candidate | Random-sample delta | Venue-matched delta | Fold delta | Year-block delta |
|---|---:|---:|---:|---:|
| Compact abstract + abstract distillation | +0.00306 | +0.00255 | +0.00154 | -0.00012 |
| Compact abstract + author masking | +0.00253 | +0.00254 | +0.00108 | +0.00287 |
| Compact abstract + ranked probability correction | +0.00244 | +0.00224 | +0.00288 | +0.00111 |

The abstract-distilled candidate was later confirmed at **Public 0.67191** (submission `59477223`). The author-masking and ranked-probability candidates remain unsubmitted trials. Their artifacts and scripts are under [`experiments/specter2_aligned/`](../experiments/specter2_aligned/) and the CSVs are in [`submissions/history/`](../submissions/history/).

## 2026-12-07 — Abstract-label distillation and cutoff calibration

Abstract-derived targets were tested as auxiliary training signals while retaining the fixed 358-paper selection. Standalone students trained from soft label distributions produced mean gains across five held-out year blocks of **+0.00288** for logistic soft labels (3/5 blocks won), **+0.00089** for abstract cosine targets (4/5), and **+0.00758** for kernel-ridge soft labels (5/5). These standalone gains did not directly translate into better ensembles when their predictions were added to the 0.67191 submission.

Follow-up calibration compared OOF predictions around the selection cutoff. The leading trial kept the original ordering, changed two selected papers, and gained an average **+0.00065** across six paired comparisons, with all six deltas positive. It remains an unsubmitted experiment; 0.67191 is still the highest confirmed Kaggle result. See the [cutoff-calibration results](../experiments/specter2_aligned/results/abstract_followup_20261207/summary.csv), [decision record](../experiments/specter2_aligned/results/abstract_followup_20261207/decision.json), and [submission registry](../submissions/registry.csv).
