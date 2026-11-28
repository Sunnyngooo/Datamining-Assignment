import unittest

from src.metrics import compute_competition_score


class CompetitionMetricTests(unittest.TestCase):
    def test_priority_zero_excludes_paper_from_list_and_coverage(self):
        result = compute_competition_score(
            labels=[5, 4, 1],
            priorities=[0, 1, 2],
            ids=["a", "b", "c"],
        )

        self.assertAlmostEqual(result["coverage"], 0.5)
        self.assertGreater(result["relevance"], 0.0)
        self.assertGreater(result["score"], 0.0)

    def test_ties_use_text_id_order(self):
        result = compute_competition_score(
            labels=[5, 1],
            priorities=[1, 1],
            ids=["2", "10"],
        )
        weight_at_second_position = 1.0 / 1.584962500721156

        self.assertAlmostEqual(
            result["relevance"],
            weight_at_second_position / (1.0 + weight_at_second_position),
        )

    def test_empty_recommendation_has_zero_score(self):
        result = compute_competition_score(
            labels=[2, 5],
            priorities=[0, 0],
            ids=["a", "b"],
        )

        self.assertEqual(result, {"relevance": 0.0, "coverage": 0.0, "score": 0.0})

    def test_rejects_nonfinite_or_negative_priorities(self):
        for priorities in ([-1], [float("nan")], [float("inf")]):
            with self.subTest(priorities=priorities):
                with self.assertRaises(ValueError):
                    compute_competition_score([3], priorities, ["a"])


if __name__ == "__main__":
    unittest.main()
