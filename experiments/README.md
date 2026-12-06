# Archived (rejected) experiments

Each topic has its own directory. Public scores are taken from `submissions/registry.csv` and `docs/experiment_log.md`. A cell with no number says "see the experiment log".

| Topic | What was tried | Main result | Why it was rejected | Files |
|---|---|---|---|---|
| `lexical_and_stacking` | TF-IDF, BGE + lexical, stacked ridge, two-head meta-stack, kNN-gain, blending SPECTER2 with TF-IDF/kNN, adaptive cutoff | Public stacked ridge 0.61972; BGE lexical 0.63258; blend kNN 0.65660; blend TF-IDF 0.65636; meta-stack 0.65798 | Lower than the fold-aligned SPECTER2 title model | `notebooks/`, `scripts/` |
| `specter2_first_runs` | SPECTER2 v1, the cleaned version + abstract, the old seed ensemble, preparation of abstracts and the old folds, abstract ensemble v3 | Public v1 0.65576; cleaned 0.65862; seed ensemble λ=0.25 selecting 380 papers 0.65502; multi-seed abstract before fold alignment 0.65662 | The folds did not yet match BGE; lower than the aligned version | `notebooks/`, `scripts/`, `results/` |
| `specter2_aligned` | Aligned folds, title ensemble, reranking of labels 4–5, hybrid, ordinal, coverage, venue-year, DeBERTa, SciNCL, Qwen, GPU input bundle | Public title aligned 0.66859; upper-tail rerank 0.66879; abstract compact 0.66851; hybrid worthwhile 0.66476. The other loss/encoder branches: see the experiment log | Did not beat the locked-in OOF acceptance criterion against the version being kept, or Public did not repeat the OOF gain | `notebooks/core`, `notebooks/losses_and_calibration`, `notebooks/other_encoders`, `scripts/`, `results/` |
| `audits_h1_h2_h3` | Audits A1–A5, proceedings adjustment H1, frozen Qwen embeddings H2, bibliographic coupling OpenAlex H3 | H1 was submitted, Public 0.66242 (`specter2_hybrid_h1_ww_top358.csv`, the file is no longer in the repo). H2/H3: see the experiment log | Not kept as the main pipeline | `scripts/` |
