import unittest

import numpy as np

from experiments.lexical_and_stacking.scripts.train_oof_meta_stack import _top_fraction_priorities


class MetaStackTests(unittest.TestCase):
    def test_selects_top_fraction_and_breaks_ties_by_text_id(self):
        priorities = _top_fraction_priorities(
            scores=np.array([0.8, 0.8, 0.2, 0.1]),
            ids=np.array(["2", "10", "3", "4"]),
            fraction=0.5,
        )

        self.assertEqual(priorities.tolist(), [1.0, 2.0, 0.0, 0.0])

    def test_rejects_nonfinite_scores(self):
        with self.assertRaises(ValueError):
            _top_fraction_priorities(
                scores=np.array([0.5, np.nan]),
                ids=np.array(["a", "b"]),
                fraction=0.5,
            )

    def test_rejects_invalid_fraction(self):
        with self.assertRaises(ValueError):
            _top_fraction_priorities(
                scores=np.array([0.5, 0.4]),
                ids=np.array(["a", "b"]),
                fraction=0.0,
            )


if __name__ == "__main__":
    unittest.main()
