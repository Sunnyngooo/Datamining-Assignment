import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.fusion import build_priority, doi_volume, venue_sample_weights  # noqa: E402
from train_fusion_ridge import INTERCEPT_SCALE, combine, drop_shared_doi, kernel_ridge  # noqa: E402


class KernelRidgeEquivalence(unittest.TestCase):
    def test_matches_weighted_primal_ridge_on_concatenated_blocks(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=(60, 5)), rng.normal(size=(60, 3))
        y = rng.normal(size=60)
        sw = rng.uniform(0.5, 2.0, size=60)
        fit, pred = np.arange(40), np.arange(40, 60)
        weights = {"a": 2.0, "b": 0.5}
        K = combine({"a": a @ a.T, "b": b @ b.T}, weights)
        dual = kernel_ridge(K, fit, pred, y, sw, [3.0])[0]

        # Same model in primal form: features [sqrt(w)*X_b, constant], centred target.
        X = np.hstack([np.sqrt(2.0) * a, np.sqrt(0.5) * b, np.full((60, 1), np.sqrt(INTERCEPT_SCALE))])
        mean = np.average(y[fit], weights=sw[fit])
        primal = Ridge(alpha=3.0, fit_intercept=False).fit(X[fit], y[fit] - mean, sample_weight=sw[fit])
        np.testing.assert_allclose(dual, primal.predict(X[pred]) + mean, rtol=1e-6, atol=1e-8)


class Helpers(unittest.TestCase):
    def test_doi_volume(self):
        doi = pd.Series(["10.1007/978-3-030-20528-7_9", "10.1109/lics65433.2025.00044",
                         "10.1145/3373718.3394787", "https://example.org/x"])
        self.assertEqual(doi_volume(doi).tolist(),
                         ["10.1007/978-3-030-20528-7", "10.1109/lics65433.2025", "10.1145/3373718", "none"])

    def test_drop_shared_doi_removes_only_held_out_dois(self):
        doi = np.array(["10.1/a", "10.1/b", "10.1/a", "", ""])
        kept = drop_shared_doi(np.array([0, 1, 3]), np.array([2, 4]), doi)
        self.assertEqual(kept.tolist(), [1, 3])

    def test_venue_weights_follow_test_mix(self):
        w = venue_sample_weights(pd.Series(["a", "a", "b", "c"]), pd.Series(["a", "b", "b"]), 0.0)
        self.assertEqual(w[3], 0.0)
        self.assertAlmostEqual(w[2] / w[0], (2 / 3 / 0.25) / (1 / 3 / 0.5))

    def test_priority_selects_top_k_and_orders_inside(self):
        p = build_priority(np.array([3.0, 2.0, 1.0]), np.array([0.0, 5.0, 9.0]), np.array(["1", "2", "3"]), 2)
        self.assertEqual(p.tolist(), [1, 2, 0])


if __name__ == "__main__":
    unittest.main()
