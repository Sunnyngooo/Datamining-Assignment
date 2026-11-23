# CO3029 — Paper Reading Priority

## Project structure

```text
assignment/
├── configs/
│   ├── base.yaml                 # Paths, seed, split, and metric
│   ├── baseline.yaml             # Baseline configuration
│   └── model_name.yaml           # Configuration for the selected method
├── data/
│   ├── raw/                      # Original Kaggle data
│   └── splits/                   # Shared train/validation IDs for all models
├── results/
│   ├── experiments/              # One separate directory per run
│   ├── metrics/                  # Overall scores and individual components
│   ├── figures/                  # EDA/evaluation charts
│   ├── tables/                   # Comparison and ablation tables
│   ├── error_analysis/           # Error examples, bias, and uncertainty
│   └── predictions/              # OOF/validation priorities
├── submissions/
│   ├── candidates/               # Candidate CSV: id, priority
│   ├── final/                    # Preserve the submitted and selected CSV
│   └── registry.csv              # File ↔ run ↔ commit ↔ Kaggle submission ID
├── reports/
│   ├── report.md                 # Report following the rubric, team, and references
│   ├── comparison.csv            # Baseline and method comparison
│   └── figures/                  # Selected figures for the report
├── scripts/
│   ├── eda.py
│   ├── train.py
│   ├── evaluate.py               # Evaluation, error analysis, and comparison summary
│   ├── predict.py                # Generate priorities for test data
│   └── validate_submission.py    # Validate 596 IDs and finite priorities
├── src/
│   ├── data/
│   │   ├── data.py               # Read, clean, and split train/validation data
│   │   └── features.py           # Text and metadata representations
│   ├── models/
│   │   ├── baseline.py
│   │   └── model.py              # Main method used for the course
│   ├── ranking.py                # Convert model output into priorities
│   ├── metrics.py                # Official metric and its components
│   └── utils.py                  # Config, seed, run ID, and artifact/manifest
├── tests/                        # Submission validation checks
├── .gitignore
├── requirements.txt
└── README.md
```
