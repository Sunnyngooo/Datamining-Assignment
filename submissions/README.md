# Kaggle submissions

| Directory / file | Contents |
|---|---|
| [`final/`](final/) | The two submissions selected as the finals, and [`manifest.json`](final/manifest.json) (SHA-256, configuration, submission ID) |
| [`history/`](history/) | Every other CSV the team still has: submitted and not submitted |
| [`registry.csv`](registry.csv) | The registry: 24 submissions to Kaggle (author, time, Public, submission ID, SHA-256) and the files that were not submitted |

## The two final submissions

| Role | File | Public | Why it was selected |
|---|---|---:|---|
| **Primary** | [`final/submission_title_e4_8seed_top358.csv`](final/submission_title_e4_8seed_top358.csv) | 0.66049 | Best OOF among the options that met the acceptance criterion set in advance (+0.0026 / +0.0028 versus the baseline, wins 3/5 folds); fully reproducible from [`notebooks/02_train_specter2_e4_8seed_kaggle.ipynb`](../notebooks/02_train_specter2_e4_8seed_kaggle.ipynb) |
| Secondary | [`final/aligned_specter_upper_tail_rerank_top358_trial.csv`](final/aligned_specter_upper_tail_rerank_top358_trial.csv) | 0.66879 | The team's highest Public score; differs from the primary final submission by 13/358 papers, and is used to split the risk on Private |

The two submissions differ by 0.008 on Public, which is within the noise of a 298-paper half. Analysis: [`docs/handoffs/2026-12-06_handoff.md`](../docs/handoffs/2026-12-06_handoff.md), section 4.

## Notes on `registry.csv`

- An empty `file`: that CSV is no longer in the repo (only the name and the score remain on Kaggle).
- `status = not submitted`: the CSV is in the repo but has never been submitted.
- `two_head_meta_stack_top333.csv` was submitted twice with the same file.
- `private_score` is filled in after the competition ends.
