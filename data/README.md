# Data

| Path | Contents | Used by |
|---|---|---|
| `raw/` | Original files downloaded from Kaggle (`train.csv`, `Test.csv`, `Submission.csv`), with CRLF line endings. **Do not edit.** | Kept as the original copy |
| `train.csv`, `Test.csv`, `Submission.csv` | The same contents as `raw/`, with only the line endings changed to LF | All of the code (`src/data/data.py`) |
| `folds/bge_oof_folds.csv` | **5 main folds** (columns `id`, `fold` = 1–5) | The main pipeline and every "aligned" experiment |
| `folds/folds.csv` | Old folds (0–4, a different split) from the first data-preparation notebook | Some old experiment notebooks |
| `cleaned/` | Cleaned data with abstracts fetched from Semantic Scholar (`abstracts_cache.jsonl`). Kept under `data/` because the notebooks of `lexical_and_stacking` and `specter2_first_runs`, and the scripts of `specter2_aligned`, all read it. | The abstract experiments (not used in the main pipeline) |

## Reading the data

Always read with `src.data.data.load_input`. `Test.csv` has **485 rows** whose author list is not inside quotes, so those rows are split into extra columns. This function reassembles those rows: it finds exactly one venue/year pair to use as the anchor and checks that the last column is a DOI or URL. A file that does not match the format raises an error instead of being read incorrectly in silence.

## Folds

`folds/bge_oof_folds.csv` = `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, stratified by `Label` and grouped by the normalized title (if the title is empty, each paper is its own group). Papers with a duplicate title therefore never sit in both the training portion and the held-out scoring portion. Recreate or check:

```bash
python scripts/make_folds.py           # check the file that is already there
python scripts/make_folds.py --write   # rewrite the file
```

The exact version `scikit-learn==1.6.1` is required; with this version the file is reproduced identically, byte for byte.

## External data

- The pretrained language model `allenai/specter2_base` (Hugging Face, revision `3447645e1def9117997203454fa4495937bfbd83`), downloaded when the notebook runs.
- The abstracts in `cleaned/` (Semantic Scholar API) and the OpenAlex data are used only in the archived (rejected) experiments; the main pipeline does not use them.
- The KMeans analysis fits TF-IDF on the titles of both train and test (labels are not used). The course Rules require this use of test metadata to be declared.
