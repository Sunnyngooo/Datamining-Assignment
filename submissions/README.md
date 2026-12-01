# Submitted files — Public scores

| File | Public | Notes |
|---|---:|---|
| `specter2_cleaned.csv` | **0.65862** | **Best.** Cleaned data + abstracts + fixed folds; top-k=360 |
| `blend_s2_tfidf_a0.9_k380.csv` | 0.65636 | Rank-blend S2⊕TF-IDF; worse than S2 cleaned |
| `specter2_priority.csv` | 0.65576 | Earlier SPECTER2 (threshold 0.25) |
| `specter2_seeds_lam0.25_k380.csv` | 0.65502 | Multi-seed ensemble (λ=0.25, k=380); **worse than single seed 42** |
| `bge_lexical_nested_v2.csv` | 0.63258 | BGE + lexical ensemble |
| `stacked_ridge_alpha5_threshold025.csv` | 0.61972 | Stacked Ridge |

Private scores unknown. **Do not retune from Public.** Best-of-all still keeps **0.65862**.

Lessons so far:
- TF-IDF blend did not beat S2 cleaned on Public.
- Multi-seed mean + disagreement selection also did **not** beat single-seed cleaned (0.65502 < 0.65862).
- kNN-gain OOF ~0.609; S2⊕kNN OOF lift only +0.002 — do not prefer for submit.
- Next branch: **frozen emb + metadata** (`notebooks/train_frozen_meta.ipynb`).

Artifacts: `results/specter2_cleaned/`, `results/tfidf/`, `results/blend_s2_tfidf/`, `results/knn_gain/`, `results/blend_s2_knn/`, `results/frozen_meta/` (after run), candidates under `submissions/candidates/`.
