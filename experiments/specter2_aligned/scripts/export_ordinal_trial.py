"""Export the prespecified ordinal blend as an optional trial alongside the baseline."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

from author_history import ORDINAL_OUTPUT, load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, Policy, load_specter, priority_for
from evaluate import ROOT
from residual_ranker import BASELINE_PATH, FRACTION
from scripts.validate_submission import validate_submission
from src.data.data import load_input


def main():
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    raw_gain = title_test.mean(axis=0)[:, 0]
    _, ordinal_gain = load_ordinal(train, test, folds, title_oof[:, 0], raw_gain)
    ids = test.id.to_numpy(dtype=str)
    prior = pd.read_csv(BASELINE_PATH, dtype={"id": str})
    np.testing.assert_array_equal(prior.id, ids)
    np.testing.assert_array_equal(prior.priority, priority_for(Policy(raw_gain, raw_gain, FRACTION), ids))

    # Reproduce the original Kaggle blend with the exact submitted baseline scores.
    blend = .80 * raw_gain + .20 * ordinal_gain
    priority = priority_for(Policy(blend, blend, FRACTION), ids)
    was = prior.priority.to_numpy() > 0
    selected = priority > 0
    if selected.sum() != 358 or np.array_equal(priority, prior.priority.to_numpy()):
        raise ValueError("Expected a distinct 358-paper submission")
    candidate = ROOT / "submissions/candidates/aligned_specter80_ordinal20_top358_trial.csv"
    result = pd.DataFrame({"id": ids, "priority": priority})
    if candidate.exists():
        pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), result)
    else:
        result.to_csv(candidate, index=False, mode="x")
    rows = validate_submission(candidate, TEST_CSV)

    audit = {
        "candidate": str(candidate), "rows": rows, "selected": int(selected.sum()),
        "shared_selected": int((was & selected).sum()),
        "added": int((~was & selected).sum()), "removed": int((was & ~selected).sum()),
        "candidate_sha256": sha256(candidate.read_bytes()).hexdigest(),
        "baseline_sha256": sha256(BASELINE_PATH.read_bytes()).hexdigest(),
        "ordinal_test_sha256": sha256((ORDINAL_OUTPUT / "ordinal_test.csv").read_bytes()).hexdigest(),
        "mode": "optional trial; original promotion decision remains unchanged",
    }
    (ORDINAL_OUTPUT / "trial_export.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
