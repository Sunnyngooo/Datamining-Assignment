"""Check reference-comparison predictions against the original OOF leaderboard proxies."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, roc_auc_score

from calibrate_grade_priors import prepare_grade_prior_policies
from evaluate_consensus_and_authors import ABSTRACT, HERE, REFERENCES, UPPER, finish_evaluation
from evaluate_grade_distribution import GAIN, read_distributions

OUTPUT = HERE.parent / "results" / "reference_pairs"


def alternatives(policies, bare, contextual):
    plain_gain = bare @ GAIN
    pair_gain = contextual @ GAIN
    average = (plain_gain + pair_gain) / 2
    upper_gate, upper_rank = policies[UPPER]
    movement = contextual - bare
    d_gain = movement @ GAIN
    select_delta = .4 * np.clip(d_gain - .25 * movement[:, 0], -.12, .12)
    order_delta = .4 * np.clip(d_gain, -.12, .12)
    options = {
        "comparison_title_only": (plain_gain, plain_gain),
        "comparison_references_only": (pair_gain, pair_gain),
        "comparison_two_views": (average, average),
        "comparison_mix20_upper": (.8 * upper_gate + .2 * average, .8 * upper_rank + .2 * average),
    }
    for name, suffix in ((UPPER, "upper"), (ABSTRACT, "abstract")):
        gate, order = policies[name]
        options["comparison_delta_" + suffix] = (gate + select_delta, order + order_delta)
    return options


def main():
    train, test, folds, original_oof, original_test, held = prepare_grade_prior_policies()
    source = OUTPUT / "graded_results"
    title, title_test, config = read_distributions(source, train, test, folds, [42])
    paired, paired_test, other = read_distributions(source, train, test, folds, [42], "context")
    if config != other or not config.get("reference_groups"):
        raise ValueError("The two views must be from the same reference-comparison run")
    oof = {key: original_oof[key] for key in REFERENCES}
    deployed = {key: original_test[key] for key in REFERENCES}
    oof.update(alternatives(oof, title, paired))
    deployed.update(alternatives(deployed, title_test.mean(axis=0), paired_test.mean(axis=0)))
    methods = tuple(name for name in oof if name not in REFERENCES)
    decision = finish_evaluation(train, test, oof, deployed, held, OUTPUT, methods)
    metrics = []
    for venue in sorted(test.venue.unique()):
        mask = train.venue.eq(venue).to_numpy()
        label = train.Label.to_numpy()[mask]
        for mode, probs in (("bare", title[mask]), ("context", paired[mask]), ("mean", (title[mask]+paired[mask])/2)):
            metrics.append(dict(venue=venue, rows=int(mask.sum()), view=mode,
                                rmse=mean_squared_error((label-1)/4, probs @ GAIN)**.5,
                                auc=roc_auc_score(label > 1, 1-probs[:, 0])))
    pd.DataFrame(metrics).to_csv(OUTPUT / "reference_diagnostics.csv", index=False)
    decision["config"] = config
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
