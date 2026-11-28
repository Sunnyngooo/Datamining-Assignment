"""Check the submission contract independently of any training model."""
import tempfile
import unittest
from pathlib import Path

from scripts.validate_submission import validate_submission


class SubmissionTests(unittest.TestCase):
    def validate(self, rows):
        with tempfile.TemporaryDirectory() as temp:
            test = Path(temp) / "test.csv"
            submission = Path(temp) / "submission.csv"
            test.write_text("id,title\na,First\nb,Second\n", encoding="utf-8")
            submission.write_text("id,priority\n" + rows, encoding="utf-8")
            return validate_submission(submission, test, expected_count=2)

    def test_zero_and_positive_priorities_are_valid(self):
        self.assertEqual(self.validate("b,0\na,2.5\n"), 2)

    def test_negative_priority_is_invalid(self):
        with self.assertRaisesRegex(ValueError, "Negative"):
            self.validate("a,-0.1\nb,1\n")

    def test_nonfinite_priorities_are_invalid(self):
        for value in ["nan", "inf", "-inf"]:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Non-finite"):
                self.validate(f"a,{value}\nb,1\n")

    def test_duplicate_id_is_invalid(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.validate("a,1\na,2\n")

    def test_wrong_id_set_is_invalid(self):
        with self.assertRaisesRegex(ValueError, "ID mismatch"):
            self.validate("a,1\nc,2\n")


if __name__ == "__main__":
    unittest.main()
