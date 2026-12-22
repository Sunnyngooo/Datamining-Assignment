# CO3029 — Paper Reading Priority

Team **bá khí** (Kaggle: Assignment Data Mining — 261). The system ranks 596 test papers for one researcher: priority `0` means do not recommend; a larger positive priority is read earlier. The competition score is the harmonic mean of relevance and coverage.

Members: Phan Ngọc Lan Chi (2352137) · Đặng Quốc Khánh (2352515) · Mai Chung Tiến (2353177) · Nguyễn Mạnh Quốc Khánh (2352525) · Ngô Diễm Quyên (2353031).

## Selected submissions

Kaggle ranks the team by the best Private score of the selected files: **0.64691**.

| Role | File | Public | Private | ID |
|---|---|---:|---:|---|
| F1 | [`submissions/final/aligned_specter_067539_u_8of9_vzm_top358.csv`](submissions/final/aligned_specter_067539_u_8of9_vzm_top358.csv) | 0.67723 | **0.64691** | `59805241` |
| F2 | [`submissions/final/aligned_specter_067723_bayes25_lcb15_top358.csv`](submissions/final/aligned_specter_067723_bayes25_lcb15_top358.csv) | 0.67652 | 0.64677 | `59842241` |
| F3 | [`submissions/final/zerocal_pure_equal_16_dual_top358.csv`](submissions/final/zerocal_pure_equal_16_dual_top358.csv) | 0.66851 | 0.64247 | `59901817` |

F1 is an 8-family venue-zero-mean consensus. F2 adds Bayes coverage-excess and an LCB penalty on that core. F3 is an equal `1/16` average of 16 native models, with no post-hoc calibration. SHA-256 hashes are in [`submissions/final/manifest.json`](submissions/final/manifest.json). The full submission log is [`submissions/README.md`](submissions/README.md).

The fully reproducible baseline is [`submissions/final/submission_title_e4_8seed_top358.csv`](submissions/final/submission_title_e4_8seed_top358.csv) (Public 0.66049).

## Approach

The taught core is **regression** of the gain `(Label − 1)/4`, trained jointly with **classification** of `Label > 1`. SPECTER2 is fine-tuned on title, venue, year and authors; the 358 papers with the highest predicted gain are recommended. **Apriori** rules and **KMeans** clusters are used for preference analysis and as recommendation baselines.

Later policies keep that selection budget and add multi-family consensus, coverage/LCB adjustments, and one uncalibrated hedge. Rejected branches are listed in [`experiments/README.md`](experiments/README.md) and [`docs/experiment_log.md`](docs/experiment_log.md).

## Reproduce

**Inputs.** `data/train.csv` and `data/Test.csv` from Kaggle. Read them with `src.data.data.load_input` (485 `Test.csv` rows have unquoted authors). Folds: `data/folds/bge_oof_folds.csv`. Details: [`data/README.md`](data/README.md). The main pipeline uses the pretrained model `allenai/specter2_base` (revision `3447645e1def9117997203454fa4495937bfbd83`). Abstracts and OpenAlex metadata are used only in archived experiments.

**Environment.**

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Analysis was checked with Python 3.13 and the pins in `requirements.txt`. `scikit-learn==1.6.1` is required to recreate the folds. Training uses the Kaggle image (`torch 2.11.0+cu130`, `transformers 5.20.2` on the recorded run).

**Seeds.** Training: 42, 123, 456, 7, 2024, 31337, 777, 1001 (model seed = seed + 1000 × fold). Folds: `random_state=42`. OOF lists: sampling seeds 42 and 137. KMeans: `random_state=42`.

**Folds, baseline training, and checks.**

```bash
python scripts/make_folds.py
# Kaggle: notebooks/02_train_specter2_e4_8seed_kaggle.ipynb, GPU T4 x1, Internet on, EPOCH_CONFIGS = [4]
python scripts/analyze_epochs_seeds.py
python scripts/validate_submission.py --submission submissions/final/submission_title_e4_8seed_top358.csv --test data/Test.csv
pytest -q
```

Expected: fold match `100.0%`; e4_8seed OOF `0.62762 / 0.62639`; submission check `VALID: 596 unique test IDs`. Local protocol: venue-matched OOF lists, official metric, acceptance only if Δ ≥ +0.001 on both sampling seeds and at least 3/5 folds are won. Metric code: [`src/metrics.py`](src/metrics.py).

**Selected files.** The three CSVs in `submissions/final/` are the submitted priorities. Regenerating F1–F3 from model outputs needs `experiments/specter2_aligned/results/aligned_specter_oof_results.zip` (SHA-256 `31347dd0bdf2f49a9c8f67d34c8e476eda13441af555e66d77756deac7e8d6c0`), then:

```bash
python experiments/specter2_aligned/results/evaluate_csroberta_gte_consensus.py --export u_8of9_vzm
python experiments/specter2_aligned/results/evaluate_bayes_lcb_final.py --export bayes25_lcb15
python experiments/specter2_aligned/results/evaluate_zero_cal_final.py --export pure_equal_16_dual
```

**Hardware and limits.** Baseline training: Kaggle T4, about 1.8 h for the recorded notebook run (40 runs with `EPOCH_CONFIGS = [4]`). Analysis: CPU, under 1 minute. CUDA retraining is not bit-stable; use the saved `.npz` and CSV files to match the submitted priorities. The KMeans analysis fits TF-IDF on train and test titles; labels are not used.

## Documentation

| Need | Where |
|---|---|
| Data, folds, external sources | [`data/README.md`](data/README.md) |
| Selected CSVs, history, registry | [`submissions/README.md`](submissions/README.md) |
| Rejected experiments | [`experiments/README.md`](experiments/README.md) |
| Decisions and full trial log | [`docs/handoffs/2026-12-06_handoff.md`](docs/handoffs/2026-12-06_handoff.md), [`docs/experiment_log.md`](docs/experiment_log.md) |
| Report evidence | [`reports/final_submission_evidence.md`](reports/final_submission_evidence.md) |
