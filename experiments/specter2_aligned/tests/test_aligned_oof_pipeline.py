import pytest
pytest.importorskip("torch"); pytest.importorskip("transformers")
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from experiments.specter2_aligned.scripts.train_aligned_oof_specter import _load_abstract_map, _paper_text


class AlignedOofPipelineTests(unittest.TestCase):
    def test_paper_text_adds_abstract_only_for_abstract_view(self):
        row = pd.Series(
            {
                "title": "A paper",
                "venue": "CAV",
                "year": 2025,
                "authors": "A. Author",
            }
        )

        title_only = _paper_text(row, "[SEP]")
        with_abstract = _paper_text(row, "[SEP]", "Verified abstract text.")

        self.assertNotIn("Abstract:", title_only)
        self.assertIn("Abstract: Verified abstract text.", with_abstract)

    def test_abstract_map_uses_only_matched_abstracts_of_minimum_length(self):
        long_text = "A" * 100
        rows = pd.DataFrame(
            [
                {
                    "id": "matched-long",
                    "abstract": long_text,
                    "status": "matched",
                    "source": "openalex",
                    "title_similarity": 0.9,
                },
                {
                    "id": "matched-short",
                    "abstract": "short",
                    "status": "matched",
                    "source": "openalex",
                    "title_similarity": 1.0,
                },
                {
                    "id": "unverified-long",
                    "abstract": long_text,
                    "status": "missing_or_unverified",
                    "source": "",
                    "title_similarity": 0.0,
                },
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "abstract_matches.csv"
            rows.to_csv(path, index=False)
            abstract_map, audit = _load_abstract_map(path, set(rows["id"]))

        self.assertEqual(abstract_map, {"matched-long": long_text})
        self.assertEqual(audit["eligible_abstracts"], 1)
        self.assertEqual(audit["eligible_title_similarity_below_0_95"], 1)

    def test_abstract_map_rejects_ids_not_in_paper_collection(self):
        row = {
            "id": "extra",
            "abstract": "A" * 100,
            "status": "matched",
            "source": "openalex",
            "title_similarity": 1.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "abstract_matches.csv"
            pd.DataFrame([row]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "match train\\+test IDs exactly"):
                _load_abstract_map(path, {"known"})


if __name__ == "__main__":
    unittest.main()
