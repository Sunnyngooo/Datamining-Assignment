# Kaggle submissions

| Directory / file | Contents |
|---|---|
| [`final/`](final/) | The two submissions selected as the finals, and [`manifest.json`](final/manifest.json) (SHA-256, configuration, submission ID) |
| [`history/`](history/) | Every other CSV the team still has: submitted and not submitted |
| [`registry.csv`](registry.csv) | Kaggle submissions (author, time, Public, submission ID, SHA-256) and local files that were not submitted |

## Final 3 Kaggle Private-LB selections (2026-12-14)

| Role | File | Public | Submission ID | Why it was selected |
|---|---|---:|---|---|
| **F1** | [`final/aligned_specter_067723_bayes25_lcb15_top358.csv`](final/aligned_specter_067723_bayes25_lcb15_top358.csv) | **0.67652** | `59842241` | Strongest local simulated Private and 5-fold CV (`+0.00070` full/priv, `+0.00207` 5-fold CV vs `0.67723`; 8-family Bayes-Optimal + LCB) |
| **F2** | [`final/aligned_specter_067723_u_723_lcb15_10fam_top358.csv`](final/aligned_specter_067723_u_723_lcb15_10fam_top358.csv) | **0.67331** | `59846269` | Positive across all 8/8 local validation protocols (10-family Risk-Averse LCB) |
| **F3** | [`final/aligned_specter_bgelarge_ord_bge20_gpu25_auth50_top358.csv`](final/aligned_specter_bgelarge_ord_bge20_gpu25_auth50_top358.csv) | **0.67215** | `59601563` | Conservative 0-swap champion-gate hedge with 4-backbone + author-masking ordering |

## Standalone reproducible reference & earlier comparison baseline

| Role | File | Public | Why it is kept in `final/` |
|---|---|---:|---|
| **Reproducible baseline** | [`final/submission_title_e4_8seed_top358.csv`](final/submission_title_e4_8seed_top358.csv) | 0.66049 | Fully reproducible end-to-end from [`notebooks/02_train_specter2_e4_8seed_kaggle.ipynb`](../notebooks/02_train_specter2_e4_8seed_kaggle.ipynb) |
| Earlier comparison baseline | [`final/aligned_specter_upper_tail_rerank_top358_trial.csv`](final/aligned_specter_upper_tail_rerank_top358_trial.csv) | 0.66879 | Reference comparison baseline (`59290828`) used in the 2026-12-06 hand-over |

The two submissions differ by 0.008 on Public, which is within the noise of a 298-paper half. Analysis: [`docs/handoffs/2026-12-06_handoff.md`](../docs/handoffs/2026-12-06_handoff.md), section 4.

## Notes on `registry.csv`

- An empty `file`: that CSV is no longer in the repo (only the name and the score remain on Kaggle).
- `status = not submitted`: the CSV is in the repo but has never been submitted.
- `two_head_meta_stack_top333.csv` was submitted twice with the same file.
- `private_score` is filled in after the competition ends.
