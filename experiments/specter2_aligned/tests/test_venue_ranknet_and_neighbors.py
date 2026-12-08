import pytest
pytest.importorskip("torch"); pytest.importorskip("transformers")
import unittest

import numpy as np
import pandas as pd
import torch

from experiments.specter2_aligned.scripts.train_hybrid_venue_oof import hybrid_loss
from experiments.specter2_aligned.scripts.train_qwen_paper_oof import nearest_papers


class VenueRankNetAndNeighborTests(unittest.TestCase):
    def test_intra_venue_drops_cross_venue_rank_term(self):
        targets = torch.tensor([[0., 0.], [1., 1.]])
        gain = torch.tensor([.5, .5])
        worthwhile = torch.tensor([0., 0.])
        weights = torch.ones(2)
        venues = torch.tensor([1, 2])
        point = hybrid_loss(gain, worthwhile, targets, venues, weights, True)
        all_pairs = hybrid_loss(gain, worthwhile, targets, venues, weights, False)
        self.assertGreater(all_pairs, point)
        same_venue = hybrid_loss(gain, worthwhile, targets, torch.ones(2, dtype=torch.long), weights, True)
        torch.testing.assert_close(same_venue, all_pairs)

    def test_neighbors_exclude_held_rows_same_title_and_same_doi(self):
        papers = pd.DataFrame({
            "title": ["Proof system", "proof system", "Proof system update", "Proof method", "System guide", "Held proof"],
            "doi": ["10.1000/a", "", "https://doi.org/10.1000/A", "", "", ""],
        })
        groups = papers.title.str.casefold().to_numpy()
        fit = np.arange(5)
        neighbors, similarity = nearest_papers(papers, fit, groups, k=2)
        self.assertEqual(set(neighbors[0]), {3, 4})
        self.assertNotIn(5, neighbors)
        self.assertTrue(np.isfinite(similarity).all())


if __name__ == "__main__":
    unittest.main()
