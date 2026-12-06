import pytest
pytest.importorskip("torch"); pytest.importorskip("transformers")
import unittest

import pandas as pd
import torch

from experiments.specter2_aligned.scripts.train_aligned_oof_specter_hybrid import (
    doi_prefix,
    masked_mean_pool,
    paper_text,
    ranknet_loss,
)


class HybridSpecterTests(unittest.TestCase):
    def test_doi_prefix(self):
        self.assertEqual(doi_prefix("10.1007/978-3-030-25543-5_23"), "10.1007")
        self.assertEqual(doi_prefix("https://doi.org/10.4230/LIPIcs.X"), "10.4230")
        self.assertEqual(doi_prefix("https://www.semanticscholar.org/paper/abc"), "s2")
        self.assertEqual(doi_prefix(None), "none")

    def test_paper_text_contains_doi_prefix_and_abstract(self):
        row = pd.Series({"title": "T", "venue": "cav", "year": 2020, "authors": "A",
                         "doi": "10.1109/lics.2017.1"})
        self.assertIn("DOI prefix: 10.1109", paper_text(row, "[SEP]"))
        self.assertIn("Abstract: X", paper_text(row, "[SEP]", "X"))

    def test_ranknet_prefers_correct_order(self):
        gains = torch.tensor([1.0, 0.0, 0.5])
        good = torch.tensor([0.9, 0.0, 0.4])
        bad = torch.tensor([0.0, 0.9, 0.4])
        self.assertLess(float(ranknet_loss(good, gains)), float(ranknet_loss(bad, gains)))

    def test_ranknet_zero_when_all_gains_equal(self):
        s = torch.tensor([0.3, 0.1], requires_grad=True)
        loss = ranknet_loss(s, torch.tensor([0.5, 0.5]))
        loss.backward()
        self.assertEqual(float(loss), 0.0)

    def test_mean_pool_ignores_padding(self):
        hidden = torch.tensor([[[1.0], [3.0], [100.0]]])
        mask = torch.tensor([[1, 1, 0]])
        self.assertAlmostEqual(float(masked_mean_pool(hidden, mask)), 2.0)


if __name__ == "__main__":
    unittest.main()

