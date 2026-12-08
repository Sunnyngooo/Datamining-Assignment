"""Summarize preserved SPECTER2 OOF evidence without retraining or tuning."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.data.data import load_input
from src.metrics import compute_competition_score


def main():
    run = json.loads((ROOT / 'experiments/specter2_first_runs/results/specter2_run.json').read_text())
    oof = pd.read_csv(ROOT / 'experiments/specter2_first_runs/results/specter2_oof.csv', dtype={'id': str})
    train, _ = load_input(ROOT / 'data/train.csv', train_flag=True)
    test, _ = load_input(ROOT / 'data/Test.csv', known_venues=set(train.venue), train_flag=False)
    data = oof.merge(train[['id', 'title']], on='id', validate='one_to_one')
    if set(data.id) != set(train.id) or len(data) != len(train):
        raise ValueError('Retained OOF IDs do not cover training rows exactly')
    threshold = run['threshold']
    data['selected'] = data.priority_score.ge(threshold)
    data['priority'] = np.where(data.selected, data.priority_score, 0)
    rows = []
    for fold, group in data.groupby('fold'):
        for scope, subset in [('all_validation', group),
                              ('test_venues', group[group.venue.isin(test.venue.unique())])]:
            rows.append(dict(fold=fold, scope=scope,
                             **compute_competition_score(subset.Label, subset.priority, subset.id),
                             selected_fraction=float(subset.selected.mean())))
    metrics = pd.DataFrame(rows)
    output = ROOT / 'experiments/specter2_first_runs/results/evaluation'
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / 'specter2_fold_metrics.csv', index=False)
    summary = metrics.groupby('scope')[['score', 'relevance', 'coverage', 'selected_fraction']].agg(['mean', 'std'])
    summary.to_csv(output / 'specter2_summary.csv')
    venue_rows = []
    for venue, group in data.groupby('venue'):
        venue_rows.append(dict(venue=venue, rows=len(group), selected=int(group.selected.sum()),
                               test_count=int(test.venue.eq(venue).sum()),
                               **compute_competition_score(group.Label, group.priority, group.id)))
    pd.DataFrame(venue_rows).to_csv(output / 'specter2_by_venue.csv', index=False)
    label_rows = []
    for scope, group in [('all_validation', data),
                         ('test_venues', data[data.venue.isin(test.venue.unique())])]:
        for label, subset in group.groupby('Label'):
            label_rows.append(dict(scope=scope, label=label, rows=len(subset),
                                   selected=int(subset.selected.sum()),
                                   selected_fraction=float(subset.selected.mean()),
                                   mean_score=float(subset.priority_score.mean())))
    pd.DataFrame(label_rows).to_csv(output / 'specter2_by_label.csv', index=False)
    false_high = data[data.Label.eq(1)].nlargest(30, 'priority_score').copy()
    false_high['error_type'] = 'Label 1 with high predicted priority'
    missed = data[data.Label.ge(4) & ~data.selected].copy()
    missed['error_type'] = 'Label 4 or 5 excluded at saved threshold'
    pd.concat([false_high, missed]).to_csv(output / 'specter2_error_examples.csv', index=False)
    print(f'Saved threshold {threshold}; no policy search or model fitting performed.')
    print(summary.round(5).to_string())
    print('Exploratory OOF: epochs and threshold were chosen using validation labels.')
    print('Pooled per-venue scores use different list sizes; do not treat them as fold scores.')
    print(f'Evidence saved to {output}')


if __name__ == '__main__':
    main()
