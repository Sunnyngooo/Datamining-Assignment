# CO3029 — Paper Reading Priority

Course project for Data Mining (CO3029). The system assigns a **priority** to each of the 596 test papers, deciding which papers are recommended and the order in which they are read. The competition score is the harmonic mean of **relevance** (good papers ranked first) and **coverage** (no missed worthwhile paper).

**Final Kaggle-verified best score (2026-12-13): 0.67723 (Rank #4, team `bá khí`, `+0.00532` over `0.67191`, `+0.01674` over `0.66049`)**, from **8-Family Venue-Zero-Mean Supermajority Consensus (`u_8of9_vzm`, Kaggle ref `59805241`)**: stacks an 8-of-9 consensus update across 8 independent pretrained families (`SPECTER2 + SciNCL + SciBERT + BGE-Large + E5-Large + MPNet + CS-RoBERTa + GTE-Large`) plus 16-seed `e3+e4` on top of the `0.67539` layered core, with per-venue zero-mean delta alignment (using no labels) to prevent cross-venue cutoff drift (`d_fld +0.00057`, `d_priv +0.00035`, `d_p05 +0.00078`, `d_auc_all +0.00039`, 1 surgical swap). [Rank #4 CSV](submissions/history/aligned_specter_067539_u_8of9_vzm_top358.csv)

**Final-Day Pure Zero-Calibration Breakthrough (2026-12-15 — Unified End-to-End V2 + Equal-1/16 Unweighted Hedge):**
- Trained 3 Unified End-to-End V2 scientific/CS encoders (`SPECTER2-V2`, `SciNCL-V2`, `CS-RoBERTa-V2` on Kaggle GPU `lancheese1906/co3029-unified-v2-clean`: 50% author dropout + 50% 224-token full-abstract dropout + RPS $2\times$ + in-batch same-venue hard-pair margin loss + Abstract-PCA48 teacher, **0 post-hoc calibration**).
- **Final Pick 3 (100% Zero-Calibration Anti-Overfit Hedge, ref `59901817`)** — [`zerocal_pure_equal_16_dual_top358.csv`](submissions/final/zerocal_pure_equal_16_dual_top358.csv): **literally equal `1/16` unweighted mean** of 16 natively trained models (zero `0.67191` champion, zero `c_VY`, zero `venue_zero_mean`, zero clipping, zero tunable weights) — achieves **#1 all-time `AUC(tv)=0.82348`**, **`5-fold CV=0.63449`**, **Public `0.66851` (`+0.00802` over `e4_8seed`)**, differing by **11 boundary papers** from `0.67723`!

**Final-Day Theoretical Breakthroughs (2026-12-14 — Bayes-Optimal Metric Decoupling + Risk-Averse LCB + 10-Family Expansion):**
- **#2 All-Time Public `0.67652` (`59842241`)** — [`aligned_specter_067723_bayes25_lcb15_top358.csv`](submissions/history/aligned_specter_067723_bayes25_lcb15_top358.csv): combines **Bayes-Optimal Coverage-Excess** (`0.25 * (P_8fam(Label>1) - E_8fam[gain])`, directly targeting the Coverage component of Harmonic Mean at the selection boundary) with **Risk-Averse Lower Confidence Bound** (`-0.15 * std_8fam`, penalizing cross-family disagreement). Strongest simulated local Private & 5-fold CV of all submissions (`d_full +0.00070`, `d_priv +0.00070`, `win_full 66.0%`, `d_p05 +0.00066`, **`d_fld +0.00207`** vs `0.67723`).
- **#3 All-Time Public `0.67638` (`59846171`)** — [`aligned_specter_067723_u_9of10_b20_lcb15_top358.csv`](submissions/history/aligned_specter_067723_u_9of10_b20_lcb15_top358.csv): expands to **9 independent families** by adding **`BAAI/bge-m3`** (568M XLM-RoBERTa SentencePiece, `corr=0.8761`, `AUC(tv)=0.80160`, `vy_pair_tv=0.75025`) with Bayes-Optimal `0.20` + LCB `0.15` (`d_full +0.00045`, `d_priv +0.00044`, `d_fld +0.00149`, `d_fwd +0.00002`).
- **Domain-Adaptive Pretraining Ablation (`59846269`, Public `0.67331`)** — adding general-domain `FacebookAI/roberta-large` (355M, `AUC(tv)=0.78736`) dilutes the 9-family ensemble, empirically confirming that CS-domain `allenai/cs_roberta_base` (125M, `AUC(tv)=0.80767`, `corr=0.8847`) outperforms a 3× larger general-domain RoBERTa by `+0.02031` AUC.

**Previous Kaggle-verified breakthrough (2026-12-12): 0.67539 (Rank #7, ref `59756224`)**, from **Layered 6-Family Unanimous Consensus** (`aligned_specter_067387_layered_e5mp_20_top358.csv`: keeps the `5/5` unanimous core of `0.67387`, adds a conservative `2/2` unanimous confirmation from `E5-Large 335M + MPNet` at `scale=0.20`, and ranks with all 6 independent GPU families + `e3+e4` + `listwise` + author-masking + `zabs15`; beat `0.67387` on all 8/8 local full-test protocols). [CSV](submissions/history/aligned_specter_067387_layered_e5mp_20_top358.csv) · [Final-submission evidence](reports/final_submission_evidence.md)

**Previous Kaggle-verified score (2026-12-11): 0.67387**, submission `59683293`. [CSV](submissions/history/aligned_specter_cons5_65_ord_4bb_e34_lw_zabs15_top358.csv)

**6-Family Expansion (2026-12-11):** Added two independent model families trained on Colab GPU (`intfloat/e5-large-v2` 335M and `sentence-transformers/all-mpnet-base-v2`, bringing the ensemble to 6 distinct pretrained families: `SPECTER2 + SciNCL + SciBERT + BGE-Large + E5-Large + MPNet`):
- [`aligned_specter_6fam_cons7_6of7_65_ord6bb_zabs15_top358.csv`](submissions/history/aligned_specter_6fam_cons7_6of7_65_ord6bb_zabs15_top358.csv) — **Public 0.67071**, **#1 local `full_596` (`0.62600`)**, **#1 `priv_298` (`0.63157`)**, **#1 within-`(venue, year)` CAV/LICS (`0.78906`)**.
- [`aligned_specter_6fam_blend_50anchor_50sixfam_top358.csv`](submissions/history/aligned_specter_6fam_blend_50anchor_50sixfam_top358.csv) — **Public 0.66917**, **#1 `AUC(TV)` (`0.82251`)**, **#1 `5-fold TV` (`0.63512`)**, **#1 worst-case `p05` floor (`0.60117`)**, independent 16-seed `e3+e4` anchor.

**Report snapshot (2026-12-10):** Public **0.67370** (`+0.00179` over `0.67191`), from **Unanimous 5-Model Consensus Selection** (only moving selection scores where all 5 models — `SPECTER2 GPU`, `SciNCL GPU`, `SciBERT GPU`, `BGE-Large 335M`, and 16-seed `e3+e4` — unanimously agree on sign; `3` swaps, `d_auc +0.00324`, within-`(venue, year)` CAV/LICS `+0.00326`, forward `2022–2026` `+0.00271`, `57.7%` direct OOF win rate over `0.67215`) paired with 4-backbone + `e3+e4` + `listwise` + author-masking ordering. Archived at [`submissions/history/aligned_specter_cons5_50_ord_4bb_e34_lw_top358.csv`](submissions/history/aligned_specter_cons5_50_ord_4bb_e34_lw_top358.csv). Previous zero-swap ordering records from the same 4-backbone series: **0.67215** (`ord_bge20_gpu25_auth50`), **0.67213** (`gpu3bb35_auth50`), **0.67211** (`ord_4bb_e34_lw`), **0.67210** (`ord_bge20_gpu20_e345_15_zabs20`), and **0.67198** (`ord_gpu25_e345_20_zabs25`).

**Previous confirmed submission (2026-12-07):** Public 0.67191 (Kaggle submission 59477223), from the compact-abstract model with abstract-label distillation. The CSV is archived at [`submissions/history/aligned_specter_with_abstract_teacher_abstract_top358_trial.csv`](submissions/history/aligned_specter_with_abstract_teacher_abstract_top358_trial.csv). The reproducible reference system below remains the title-and-metadata SPECTER2 pipeline.

**Reproducible reference system:** fine-tune `allenai/specter2_base` on the title and the metadata, with two outputs: a **regression** of the usefulness score `(Label − 1)/4` and an auxiliary **classification** of `Label > 1`. The model is trained for 4 epochs × 8 seeds × 5 folds, the predictions are averaged across seeds, and the **358/596 papers** with the highest predicted scores are recommended.

## Team

| Information | Value |
|---|---|
| Kaggle team name | `bá khí` |
| Members (full name – MSSV) | Phan Ngọc Lan Chi (2352137) · Đặng Quốc Khánh (2352515) · Mai Chung Tiến (2353177) · Nguyễn Mạnh Quốc Khánh (2352525) · Ngô Diễm Quyên (2353031) |
| Final 3 Kaggle Private-LB picks | **Pick 1:** `aligned_specter_067539_u_8of9_vzm_top358.csv` (`59805241`, **0.67723**, Rank #4) · **Pick 2:** `aligned_specter_067723_bayes25_lcb15_top358.csv` (`59842241`, **0.67652**, #1 local Private/CV) · **Pick 3 (0-Cal Hedge):** `zerocal_pure_equal_16_dual_top358.csv` (`59901817`, **0.66851**, 1/16 equal-weight, #1 AUC `0.82348`, 11 swaps independent) |

## Results

| Submission | OOF / Local Verification | Public | Submission ID |
|---|---:|---:|---|
| **2026-12-13 (Rank #4, All-Time Best)** [8-Family `u_8of9_vzm`](submissions/history/aligned_specter_067539_u_8of9_vzm_top358.csv) | **+0.00057 5-fold CV, +0.00078 `p05`, +0.00035 priv vs 0.67539** (8 families, 1 swap) | **0.67723** | `59805241` |
| **2026-12-14 (#2 All-Time)** [8-Family Bayes-Optimal + LCB](submissions/history/aligned_specter_067723_bayes25_lcb15_top358.csv) | **+0.00070 full/priv, 66.0% wins, +0.00207 5-fold CV vs 0.67723** (4 swaps) | **0.67652** | `59842241` |
| **2026-12-14 (#3 All-Time)** [9-Family (`+BGE-M3`) Bayes + LCB](submissions/history/aligned_specter_067723_u_9of10_b20_lcb15_top358.csv) | **+0.00045 full/priv, +0.00149 5-fold CV, +0.00002 fwd vs 0.67723** (9 families, 2 swaps) | **0.67638** | `59846171` |
| **2026-12-12 (Rank #7)** [Layered 6-Family consensus](submissions/history/aligned_specter_067387_layered_e5mp_20_top358.csv) | **All 8/8 protocols > 0.67387** (`d_full +0.00069`, `d_vy +0.00087`, 6 families) | **0.67539** | `59756224` |
| **2026-12-13** [8-Family `vzm_L2_4of4_30`](submissions/history/aligned_specter_067539_vzm_L2_4of4_30_top358.csv) | +0.00056 full, +0.00143 `p05`, +0.00163 `AUC(all)` vs 0.67539 (7 swaps) | **0.67417** | `59805148` |
| **2026-12-11** [Consensus submission](submissions/history/aligned_specter_cons5_65_ord_4bb_e34_lw_zabs15_top358.csv) | Unanimous 5/5 (`scale=0.65`) + `zabs15` | **0.67387** | `59683293` |
| **2026-12-12** [Hybrid 50/50 6-Family consensus](submissions/history/aligned_specter_067387_hybrid_50_cons5_50_cons6of7_top358.csv) | All 8/8 protocols > 0.67387 (`d_p05 +0.00114`, `VY-CL +0.00147`, 1 swap) | **0.67378** | `59756173` |
| **2026-12-12** [6-Family 0-swap ordering on 0.67387](submissions/history/aligned_specter_067387_ord0_6bb_zabs_top358.csv) | All 5/5 scopes > 0.67387 (0 swaps, `77.8%` wins) | **0.67378** | `59756088` |
| **2026-12-14** [10-Family (`+RoBERTa-Large`) LCB](submissions/history/aligned_specter_067723_u_723_lcb15_10fam_top358.csv) | 8/8 local metrics > 0.67723 (DAPT ablation: general RoBERTa-Large dilutes 9-fam) | **0.67331** | `59846269` |
| **2026-12-13** [8-Family `u_8of9_vzm_35`](submissions/history/aligned_specter_067539_u_8of9_vzm_35_top358.csv) | `scale=0.35` ablation (`d_fld -0.00017` vs `0.67723`) | **0.67254** | `59805658` |
| **2026-12-10** [5-model consensus `cons5`](submissions/history/aligned_specter_cons5_50_ord_4bb_e34_lw_top358.csv) | **+0.00120 all / +0.00326 VY-CL / +0.00271 fwd** (3 unanimous swaps) | **0.67370** | `59632359` |
| **2026-12-09** [BGE-Large title and GPU ensemble](submissions/history/aligned_specter_bgelarge_ord_bge20_gpu25_auth50_top358.csv) | +0.00054–+0.00115 vs 0.67191 (0 swaps, 74.7%+ wins, 4 backbones) | **0.67215** | `59601563` |
| **2026-12-09** [Three-backbone ordering](submissions/history/aligned_specter_067191_gpu3bb35_auth50_ordonly_top358_final.csv) | +0.00033–+0.00078 vs 0.67191 (0 swaps, 70.1%+ wins) | **0.67213** | `59558784` |
| **2026-12-10** [Four-backbone ordering](submissions/history/aligned_specter_067215_plus_ord_4bb_e34_lw_top358.csv) | +0.00007–+0.00018 vs 0.67215 (0 swaps, 58.1% wins vs 0.67215) | **0.67211** | `59632295` |
| **2026-12-10** [BGE-Large dual view `zabs20`](submissions/history/aligned_specter_bgelarge_ord_bge20_gpu20_e345_15_zabs20_top358.csv) | +0.00069–+0.00191 vs 0.67191 (0 swaps, 77.1% wins) | **0.67210** | `59631980` |
| **#6 Public (2026-12-09):** [`aligned_specter_067191_ord_gpu25_e345_20_zabs25_top358.csv`](submissions/history/aligned_specter_067191_ord_gpu25_e345_20_zabs25_top358.csv) | +0.00077–+0.00160 vs 0.67191 (0 swaps, **85.3%+ wins**) | **0.67198** | 2026-12-09 |
| Previous best (2026-12-07): [`aligned_specter_with_abstract_teacher_abstract_top358_trial.csv`](submissions/history/aligned_specter_with_abstract_teacher_abstract_top358_trial.csv) | — | **0.67191** | 59477223 |
| **2026-12-11** [6-Family `6/7` consensus](submissions/history/aligned_specter_6fam_cons7_6of7_65_ord6bb_zabs15_top358.csv) | **`full_596` 0.62600 / `priv_298` 0.63157 / `VY-CL` 0.78906** (6 families) | **0.67071** | 2026-12-11 |
| **#1 OOF & Forward 22–26 (2026-12-09):** [`aligned_specter_both_e345_20_gpu15_zabs25_top358.csv`](submissions/history/aligned_specter_both_e345_20_gpu15_zabs25_top358.csv) | +0.00099–+0.00265, **fwd +0.00408** (4 swaps, 7/7 gates) | **0.67037** | 2026-12-09 |
| Clean Colab 3-backbone + SciBERT + author-masking: [`aligned_specter_clean_div_3bb10_sb8_auth50_top358_trial.csv`](submissions/history/aligned_specter_clean_div_3bb10_sb8_auth50_top358_trial.csv) | +0.00101–+0.00191 vs 0.67191 (7/7 gates, `adv_auc` 0.50–0.53) | **0.66989** | 2026-12-08 |
| **2026-12-11** [6-Family 50/50 independent anchor](submissions/history/aligned_specter_6fam_blend_50anchor_50sixfam_top358.csv) | **`AUC` 0.82251 / `5-fold TV` 0.63512 / `p05` 0.60117** (16-seed anchor) | **0.66917** | 2026-12-11 |
| GPU 3-backbone (20%) + 5-Encoder (10%) + author-masking (5 swaps): [`aligned_specter_gpu_3bb_20_5enc10_auth50_top358_trial.csv`](submissions/history/aligned_specter_gpu_3bb_20_5enc10_auth50_top358_trial.csv) | +0.00108–+0.00205 vs 0.67191 (7/7 gates) | 0.66592 | 2026-12-09 |
| **2026-12-15 (Final Pick 3 — 0-Cal Equal 1/16)** [Zero-Cal Equal 1/16 Dual](submissions/final/zerocal_pure_equal_16_dual_top358.csv) | **0 hyperparameters, 0 calibration: #1 `AUC(tv)=0.82348`, `5-fold CV=0.63449`** (11 swaps vs 0.67723) | **0.66851** | `59901817` |
| **2026-12-15** [Zero-Cal Title-Only (`+V2t`)](submissions/history/zerocal_pure_9fam_V2t_e34_hp_top358.csv) | 0 test abstracts, 0 calibration: #1 `old 2016–19=0.61272`, `5-fold CV=0.63405` (10 swaps) | **0.66213** | `59901822` |
| **2026-12-15** [Zero-Cal Pure Dual (`+V2d`)](submissions/history/zerocal_pure_9fam_V2d_dual_hp_e34_a3_top358.csv) | 0 calibration: `full=0.62329`, `priv=0.62918`, `p05=0.59714`, `AUC=0.82347` (8 swaps) | **0.66088** | `59901804` |
| Reproducible baseline: [`submission_title_e4_8seed_top358.csv`](submissions/final/submission_title_e4_8seed_top358.csv) | **0.62762 / 0.62639** | 0.66049 | reproducible ref |
| Earlier comparison baseline: [`aligned_specter_upper_tail_rerank_top358_trial.csv`](submissions/final/aligned_specter_upper_tail_rerank_top358_trial.csv) | comparison baseline | 0.66879 | 59290828 |
| Baseline: association rules (Apriori) | 0.5606 / 0.5582 | not submitted | — |
| Baseline: KMeans (worthwhile rate of the cluster) | 0.5332 / 0.5307 | not submitted | — |
| Baseline: venue base rate only | 0.5008 / 0.4979 | not submitted | — |

Our three final Private-LB selections intentionally combine two top calibrated consensus/Bayes-LCB models (**Pick 1: `0.67723`, Rank #4**, `submissions/final/aligned_specter_067539_u_8of9_vzm_top358.csv`; **Pick 2: `0.67652`**, `submissions/final/aligned_specter_067723_bayes25_lcb15_top358.csv`, #1 local simulated Private and 5-fold CV) with one **100% zero-calibration, zero-hyperparameter independent hedge** (**Pick 3: `0.66851`**, `submissions/final/zerocal_pure_equal_16_dual_top358.csv`, equal `1/16` unweighted mean, #1 all-time `AUC(tv)=0.82348`, 11 boundary papers apart from Pick 1) to guarantee anti-overfit robustness on Private LB. See the [2026-12-06 hand-over](docs/handoffs/2026-12-06_handoff.md) and [`submissions/README.md`](submissions/README.md).

## Method

```
train.csv / Test.csv (title, venue, year, authors)
        │  src/data/data.py: read and fix 485 Test.csv rows with shifted columns
        ▼
"Title: … [SEP] Venue: …; Year: …; Authors: …"   (at most 128 tokens)
        │
        ▼
SPECTER2 fine-tune, 2 outputs
  • regression gain = (Label−1)/4          (MSE)          ← used for ranking
  • classification Label > 1               (BCE × 0.2)    ← auxiliary objective while training
4 epochs × 8 seeds × 5 folds (data/folds/bge_oof_folds.csv)
        │
        ▼
Average gain across the 8 seeds (each seed = average of the 5 fold models)
        │
        ▼
Select the 358/596 papers with the highest gain → priority = gain − min + 1; the remaining papers have priority = 0
```

| Course method | Role |
|---|---|
| **Regression** | Primary output of SPECTER2; it produces the priority directly |
| **Classification** | Auxiliary output (`Label > 1`), trained jointly so the encoder learns the "worthwhile" boundary |
| **Association rules (Apriori)** | Preference analysis by title phrases; a recommendation baseline based on the rules ([`insight_rules_clusters.py`](scripts/insight_rules_clusters.py)) |
| **Clustering (KMeans)** | A topic map and error analysis by cluster; a recommendation baseline by cluster |

The branches in the initial design (TF-IDF Ridge, frozen embeddings + metadata, kNN-gain, a multi-branch ensemble, seed-disagreement penalty) were all tried and rejected because they did not pass the acceptance criterion. Results for each branch: the [2026-12-06 hand-over](docs/handoffs/2026-12-06_handoff.md) and the [experiment log](docs/experiment_log.md).

## Repository structure

```
├── data/                    Kaggle data, folds, and data/cleaned/ — see data/README.md
├── notebooks/
│   ├── 01_eda.ipynb                              Data analysis
│   └── 02_train_specter2_e4_8seed_kaggle.ipynb   Main pipeline (train on Kaggle)
├── scripts/                 make_folds, OOF analysis, insights, validation (main pipeline)
├── experiments/             Archived (rejected) experiments, one directory per topic — see experiments/README.md
├── src/                     Data loading (data/), title normalization, the competition metric (metrics.py)
├── results/
│   ├── model/               Notebook 02 output (runs/, OOF, summary, manifest)
│   ├── analysis/            Configuration comparison, Public vs Private, error cases
│   └── insights/            Association-rule tables, cluster tables, baseline scores
├── submissions/             final/, history/, registry.csv — see submissions/README.md
├── docs/                    Experiment log and the hand-overs
├── reports/                 Final report
└── tests/                   Unit tests of the main pipeline (metric, submission file)
```

## Reproduction

### 1. Environment

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

- The analysis part runs on CPU and was checked with Python 3.13 and the exact versions in `requirements.txt`. **`scikit-learn==1.6.1` is required** to recreate the folds identically.
- Training runs on Kaggle with the preinstalled libraries. The final-submission run used torch 2.11.0+cu130 and transformers 5.20.2 (recorded in `results/model/manifest.json`).
- Seeds: training uses 42, 123, 456, 7, 2024, 31337, 777, 1001 (the actual seed of each model = seed + 1000 × fold); folds use `random_state=42`; OOF evaluation uses sampling seeds 42 and 137; KMeans uses `random_state=42`.

### 2. Folds

```bash
python scripts/make_folds.py        # expected: "Match with data/folds/bge_oof_folds.csv: 100.0%"
```

### 3. Train (Kaggle, GPU)

1. Create a Kaggle Dataset in **Private** mode, containing `data/train.csv`, `data/Test.csv`, and `data/folds/bge_oof_folds.csv`.
2. Import [`notebooks/02_train_specter2_e4_8seed_kaggle.ipynb`](notebooks/02_train_specter2_e4_8seed_kaggle.ipynb). Add Input is the dataset just created.
3. Settings: Accelerator **GPU T4 x1**, **Internet On** (to download SPECTER2 from Hugging Face).
4. **Save Version → Save & Run All**. The run on 2026-12-06 took **1.84 hours** for 120 training runs (3 epoch configurations × 8 seeds × 5 folds). To reproduce only the final submission, set `EPOCH_CONFIGS = [4]`, which reduces this to 40 runs.
5. Download `co3029_epochs_seeds_results.zip` from the Output tab and extract it: the `runs/` directory → `results/model/runs/`, the files in `results/` → `results/model/`, and the file `submission_title_e4_8seed_top358.csv` → `submissions/final/`.

### 4. Evaluation, analysis, and checks (CPU, under 1 minute)

```bash
python scripts/analyze_epochs_seeds.py
python scripts/simulate_public_noise.py
python scripts/insight_rules_clusters.py
python scripts/export_taught_baselines.py
python scripts/validate_submission.py --submission submissions/final/submission_title_e4_8seed_top358.csv --test data/Test.csv
pytest -q               # 12 passed if torch is not installed; 22 passed if torch and transformers are installed
```

Expected results (from the `.npz` files already in the repo):

| Quantity | Value | Where |
|---|---|---|
| OOF e4_8seed (sampling seed 42 / 137) | 0.62762 / 0.62639 | `results/analysis/configs.csv` |
| Δ e4_8seed versus the e3_3seed baseline | +0.00259 / +0.00275, wins 3/5 folds | same as above |
| Correlation of the Public–Private gap | 0.056 | `analysis/public_private.json` |
| Standard deviation of the Public score (298 papers) | 0.0215 | output of `simulate_public_noise.py` |
| Apriori / KMeans (OOF, seed 42) | Apriori 0.5606 (matches across platforms); KMeans ≈ 0.533 on Linux, 0.528 on Windows | `results/insights/rule_recommender_scores.csv`, output of `export_taught_baselines.py` |
| Reproducible baseline (`0.66049`) vs earlier comparison baseline (`0.66879`) | 13 papers in / 13 papers out | `analysis/test_differences.csv` |

The tables in `results/insights/` were created on Linux (Python 3.13, versions in `requirements.txt`). KMeans/SVD can shift slightly across platforms: a few boundary papers change cluster, silhouette about ±0.01; cluster conclusions unchanged. Rerunning the script overwrites committed tables; restore with `git checkout -- results/insights`.

### 5. Checking the submission file

Use `scripts/validate_submission.py` as above (expected `VALID: 596 unique test IDs`). The SHA-256 hashes of the three final submissions (F1–F3) and the reference baselines are recorded in [`submissions/final/manifest.json`](submissions/final/manifest.json).

### 6. Pending artifacts checklist (for full F1/F2 OOF reproduction & report placeholders)

To reproduce **F1 (`0.67652`)** and **F2 (`0.67331`)** end-to-end from archived model outputs and fill the remaining OOF placeholders in the report (Table 14 `tab:final-abs` for F1/F2 and optional F1 column in Table 15 `tab:groups`), add the following 3 artifact files to the repository:

1. `experiments/specter2_aligned/results/aligned_specter_oof_results.zip` (original 264,409-byte archive, SHA-256 `31347dd0bdf2f49a9c8f67d34c8e476eda13441af555e66d77756deac7e8d6c0`)
2. `experiments/specter2_aligned/results/e5_mpnet_consensus_20261211/extracted/e5_large_predictions.npz` (from `notebooks/train_e5_mpnet_clean_colab.ipynb`)
3. `experiments/specter2_aligned/results/e5_mpnet_consensus_20261211/extracted/mpnet_predictions.npz` (from `notebooks/train_e5_mpnet_clean_colab.ipynb`)

Once added, run `experiments/specter2_aligned/results/evaluate_bayes_lcb_final.py` and `evaluate_10fam_final.py` (with `lightgbm` now in `requirements.txt`) to compute unified Pooled / 2022–2026 / Resampled OOF `Q, R, HM` and group-wise error metrics for F1 and F2.

## Local evaluation

- **Venue-matched OOF:** from the OOF predictions of the papers that belong to the 4 venues present in the test set, draw 500 lists × 596 papers matching the test set's paper count per venue (sampling seeds 42 and 137), select the top 358, score them with the official metric on two halves of 298 papers (like Public/Private), then take the mean. Every option is compared on the **same** lists.
- **Outer fold:** each fold's own score, used to count how many folds are won.
- **Acceptance criterion for an option (set before the run):** Δ ≥ +0.001 on **both** sampling seeds **and** wins ≥ 3/5 folds against the option currently in use.
- The metric is implemented in [`src/metrics.py`](src/metrics.py) and checked by `tests/test_metrics.py`.

## Hardware, time, and limits

- Training: Kaggle GPU T4, about 1.8 hours. Analysis: CPU, under 1 minute.
- Retraining on a GPU can shift the scores slightly, because computation on CUDA is not fully deterministic. To match byte for byte, use the saved `.npz` and CSV files.
- The notebook needs Internet to download SPECTER2.
- **Earlier comparison baseline (`0.66879`) and F1/F2 OOF regeneration:** depend on the archived OOF inputs listed in Section 6 above (`aligned_specter_oof_results.zip` and `e5_large` / `mpnet` `.npz`). The procedure that produced them is recorded in the [experiment log](docs/experiment_log.md).
- **Using test metadata without labels:** the KMeans analysis fits TF-IDF on the titles of both train and test. The main pipeline does not use this information.

## Documentation

- [Hand-over 2026-12-06](docs/handoffs/2026-12-06_handoff.md): epoch/seed experiments, Public noise analysis, Apriori, KMeans, and the decisions that were locked in.
- [Hand-over 2026-12-05](docs/handoffs/2026-12-05_handoff.md) and the [experiment log](docs/experiment_log.md): every direction tried before that.
- [`data/README.md`](data/README.md): the data source, how to read the data, the folds, and external data.
