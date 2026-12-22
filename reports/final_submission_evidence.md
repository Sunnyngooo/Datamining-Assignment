# Evidence for the final-submission report

## Current selected finals

The three files selected for the Private leaderboard are:

| Role | File | Public | Private | Submission ID |
|---|---|---:|---:|---|
| F1 | `submissions/final/aligned_specter_067539_u_8of9_vzm_top358.csv` | 0.67723 | 0.64691 | `59805241` |
| F2 | `submissions/final/aligned_specter_067723_bayes25_lcb15_top358.csv` | 0.67652 | 0.64677 | `59842241` |
| F3 | `submissions/final/zerocal_pure_equal_16_dual_top358.csv` | 0.66851 | 0.64247 | `59901817` |

The table below is the 10 December report snapshot and is kept as historical evidence.

## Report snapshot and Kaggle IDs

The report snapshot from 10 December 2026 is [`fbbfd5be3bb43533b0f2bc54866d07c6e830cec2`](https://github.com/Sunnyngooo/Datamining-Assignment/commit/fbbfd5be3bb43533b0f2bc54866d07c6e830cec2). This commit identifies the historical implementation and submission files. The later handoff commit adds verification and reproducibility artifacts.

| Snapshot label | Public | Kaggle submission ID | CSV |
|---|---:|---:|---|
| Champion (base) | 0.67191 | `59477223` | [Compact abstract + abstract-only distillation](../submissions/history/aligned_specter_with_abstract_teacher_abstract_top358_trial.csv) |
| Snapshot F1 | 0.67370 | `59632359` | [Unanimous 5-model selection and 4-backbone ordering](../submissions/history/aligned_specter_cons5_50_ord_4bb_e34_lw_top358.csv) |
| Snapshot F2 (working mapping) | 0.67215 | `59601563` | [BGE-Large title + 3-backbone ordering](../submissions/history/aligned_specter_bgelarge_ord_bge20_gpu25_auth50_top358.csv) |
| Snapshot F3 | 0.67210 | `59631980` | [BGE-Large dual view + GPU ensemble + e3/e4/e5 ordering](../submissions/history/aligned_specter_bgelarge_ord_bge20_gpu20_e345_15_zabs20_top358.csv) |
| After the snapshot, 11 December | 0.67387 | `59683293` | [Later consensus submission](../submissions/history/aligned_specter_cons5_65_ord_4bb_e34_lw_zabs15_top358.csv) |

These snapshot labels are historical. They are not the current F1/F2/F3 selections. Snapshot F1 and snapshot F3 match the coefficient lists cited in the report TODO. Snapshot F2 uses the 0.67215 reference identified in the archived evaluator. If a draft uses the ordering-only consensus variant as snapshot F2, its Public score is 0.67211 and its ID is `59632295`. The older GPU three-backbone ordering reference is 0.67213, ID `59558784`. The [Kaggle evidence JSON](kaggle_submission_evidence_20261211.json) records the original timestamps and exact SHA-256 matches for all seven files. Private scores were absent in the retrieved listing.

## Coefficients and model selection

Let `G` and `O` be the champion's selection and ordering scores. `z(x, ref)` standardizes `x` and then applies the mean and standard deviation of `ref`. `A` is the ordering change from the author-mask policy relative to the compact-abstract policy. All policies select the best 358 of 596 according to their selection scores, then order the retained papers by their ordering scores.

- **F1 selection.** Compute `z(model_gain, G) − G` for GPU SPECTER2, SciNCL, SciBERT, BGE-Large title and the e3/e4 average. When the five differences are all strictly positive or all strictly negative, add `0.50 × clip(median(differences), −0.10, +0.10)` to `G`. Other papers retain `G`.
- **F1 ordering.** `0.40 O + 0.35 mean(z(four backbones, O)) + 0.15 z(e3/e4, O) + 0.10 z(listwise, O) + 0.50 A`. The four backbones are the three GPU models and BGE-Large title. The e3/e4 scores average the two eight-seed epoch configurations.
- **F2 ordering.** `0.55 O + 0.25 z(mean(GPU models), O) + 0.20 z(BGE-Large title, O) + 0.50 A`. It reuses `G` for selection.
- **F3 ordering.** `0.45 O + 0.20 z(mean(GPU models), O) + 0.20 z(BGE-Large dual view, O) + 0.15 z(e3/e4/e5, O) + 0.50 A + 0.20 D`. `D` is the title-to-abstract SPECTER2 gain change, centered over the eligible papers, clipped to ±0.15 and set to zero for other papers. BGE dual view uses title gain plus 0.50 times its own centered, clipped abstract-view correction. F3 reuses `G` for selection.

The formulas are constants in the evaluated code, with no fit of these coefficients inside the OOF loop. The archived consensus script compares **11 policies**, including the champion and the 0.67215 reference, for **9 alternatives**. Its separate cutoff sensitivity comparison uses **7** values for the 0.67215 reference. The BGE-Large script compares **10 policies**, including the champion and the 0.67213 reference, for **8 alternatives**. Git establishes which formulas were evaluated. It provides no dated preregistration establishing that the chosen coefficients preceded all exploratory OOF comparisons. Describe the results as comparisons of a finite, fixed set of candidate formulas on reused OOF data. [Consensus evaluator](../experiments/specter2_aligned/results/evaluate_consensus5.py) · [BGE-Large evaluator](../experiments/specter2_aligned/results/evaluate_bge_large.py)

## Absolute OOF metrics and one-command reproduction

`Q` is the log-discounted relevance of the ranked selected papers. `R` is recall among papers with `Label > 1`. `HM` is their harmonic mean. The BGE-Large leaderboard records mean **changes in HM**, including +0.000538 for F2 and +0.000695 for F3 on random train samples relative to the champion. It does not contain absolute `Q` and `R`. Report those components from the same evaluation protocol. [Scoring implementation](../src/metrics.py) · [Archived OOF deltas](../experiments/specter2_aligned/results/bge_large_20261209/leaderboard.csv)

With the original `aligned_specter_oof_results.zip` in `experiments/specter2_aligned/results/`, run from the repo root in the existing Python environment:

```sh
python scripts/reproduce_final_report.py
```

The command accepts `--aligned-archive /path/to/aligned_specter_oof_results.zip` for an archive stored elsewhere. It verifies the original archive digest, rebuilds the four ranking policies from the frozen outputs, checks regenerated test priorities against the four Kaggle-verified CSVs and writes `reports/final_reproduction/oof_q_r.csv`. The output labels pooled OOF, the 2022–2026 subset of OOF, and the paired resampling scopes separately. For resampled results, `HM` is the average of per-split harmonic means. The 2022–2026 OOF subset uses the original grouped folds.

**Pending source for Q/R.** The exact historical aligned prediction ZIP (264,409 bytes, SHA-256 `31347dd0bdf2f49a9c8f67d34c8e476eda13441af555e66d77756deac7e8d6c0`) is missing from this checkout. The earlier interactive Kaggle download is absent from Downloads, and the saved notebook run has no downloadable output. The aligned GPU **input** bundle contains inputs for training. It cannot supply the earlier run's predictions. The one-command verification of the archived CSVs and current GPU result works now:

```sh
python scripts/reproduce_final_report.py --verify-only
```

The repository now contains the original [three-backbone GPU results](../experiments/specter2_aligned/results/co3029_multibackbone_clean_gpu_results.zip), the compact abstract, hard-pair, listwise, venue-weighted and ordinal outputs, and the BGE title embedding cache. These support the reconstruction once the historical aligned archive is restored. The command reproduces scoring and CSV generation from model outputs. GPU model training is described below.

## Training and runtime settings for the methods section

| Component | Recorded configuration | Evidence and limitations |
|---|---|---|
| Colab GPU RPS + abstract teacher | `allenai/specter2_base`, `malteos/scincl`, `allenai/scibert_scivocab_uncased`. 5 aligned folds × seeds `42, 123, 456` per backbone, 3 epochs, batch 16, LR `2e-5`, max length 96, abstract loss weight `0.35`. | Settings are in `manifest.json` inside the verified GPU ZIP. The notebook requests GPU. The exact device and installed package versions were not stored in the ZIP. The manifest's executed source SHA-256 is `3945fed6cb6b2bed56e0f0c9b5ac2b57a95fb9a7b6857b99f92df9cd693f797f`. The current notebook embeds a later source revision, so the original outputs are the byte-verified evidence. |
| Colab Direction B, BGE-Large dual view | `BAAI/bge-large-en-v1.5`, 5 aligned folds × seeds `42, 123`, 3 epochs, max length 256, LR `1.5e-5`, layer-wise LR decay `0.92`, micro-batch 8 × 2 gradient accumulation. Notebook requests GPU. Training selects BF16 when supported, otherwise FP16. | Model and seeds are confirmed in the archived NPZ. Remaining settings come from the notebook and trainer. The notebook recommends L4 and also supports T4/A100. The runtime SKU and actual installed versions are not stored in the archived BGE output. |
| e3/e4/e5 title predictions | SPECTER2 title + metadata on the same five folds, eight seeds for each of three epoch configurations. | This run was on Kaggle T4. See the [epoch/seed handoff](../docs/handoffs/2026-12-06_handoff.md). |

[Three-backbone notebook](../notebooks/train_multibackbone_clean_colab.ipynb) · [BGE-Large notebook](../notebooks/train_bge_large_absdrop_colab.ipynb) · [BGE-Large trainer](../scripts/train_bge_large_absdrop.py)
