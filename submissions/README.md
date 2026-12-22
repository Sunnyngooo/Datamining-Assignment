# Kaggle submissions

| Directory / file | Contents |
|---|---|
| [`final/`](final/) | The three submissions selected for the Private leaderboard, the reproducible baseline, the earlier comparison baseline, and [`manifest.json`](final/manifest.json) (SHA-256, configuration, submission ID, Public and Private scores) |
| [`history/`](history/) | Every other CSV the team still has: submitted and not submitted |
| [`registry.csv`](registry.csv) | Kaggle submissions (author, time, Public, Private, submission ID, SHA-256) and local files that were not submitted |

## Final 3 Kaggle Private-LB selections

| Role | File | Public | Private | Submission ID | Why it was selected |
|---|---|---:|---:|---|---|
| **F1** | [`final/aligned_specter_067539_u_8of9_vzm_top358.csv`](final/aligned_specter_067539_u_8of9_vzm_top358.csv) | **0.67723** | **0.64691** | `59805241` | Best Public and best Private among the selected files; 8-family venue-zero-mean consensus |
| **F2** | [`final/aligned_specter_067723_bayes25_lcb15_top358.csv`](final/aligned_specter_067723_bayes25_lcb15_top358.csv) | **0.67652** | **0.64677** | `59842241` | 8-family Bayes coverage-excess + risk-averse LCB on the F1 core |
| **F3** | [`final/zerocal_pure_equal_16_dual_top358.csv`](final/zerocal_pure_equal_16_dual_top358.csv) | **0.66851** | **0.64247** | `59901817` | Equal `1/16` unweighted dual average, no post-hoc calibration |

Kaggle ranks the team by the best Private score of the selected files: **0.64691**.

## Standalone reproducible reference & earlier comparison baseline

| Role | File | Public | Why it is kept in `final/` |
|---|---|---:|---|
| **Reproducible baseline** | [`final/submission_title_e4_8seed_top358.csv`](final/submission_title_e4_8seed_top358.csv) | 0.66049 | Fully reproducible end-to-end from [`notebooks/02_train_specter2_e4_8seed_kaggle.ipynb`](../notebooks/02_train_specter2_e4_8seed_kaggle.ipynb) |
| Earlier comparison baseline | [`final/aligned_specter_upper_tail_rerank_top358_trial.csv`](final/aligned_specter_upper_tail_rerank_top358_trial.csv) | 0.66879 | Reference comparison baseline (`59290828`) used in the 2026-12-06 hand-over |

The reproducible baseline and the earlier comparison baseline differ by 0.008 on Public, which is within the noise of a 298-paper half. Analysis: [`docs/handoffs/2026-12-06_handoff.md`](../docs/handoffs/2026-12-06_handoff.md), section 4.

## Notes on `registry.csv`

- An empty `file`: that CSV is no longer in the repo (only the name and the score remain on Kaggle).
- `status = not submitted`: the CSV is in the repo but has never been submitted.
- `two_head_meta_stack_top333.csv` was submitted twice with the same file.
- `private_score` is filled for the three selected final submissions.
