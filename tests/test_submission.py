import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pillbox4.official import ImageRecord
from pillbox4.submission import validate, write_submission


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.csv = Path(tmp.name) / "out.csv"
        self.photos = {3: ImageRecord(Path("3.png"), 20, 30)}
        self.row = dict(image_id=3, category_id=7, bbox=[2, 3, 10, 10], score=0.9)

    def test_valid(self):
        write_submission(self.csv, [self.row])
        self.assertEqual(validate(self.csv, self.photos, [7]), 1)
        with self.assertRaises(FileExistsError):
            write_submission(self.csv, [self.row])

    def test_coverage(self):
        write_submission(self.csv, [])
        with self.assertRaisesRegex(ValueError, "Missing"):
            validate(self.csv, self.photos, [7])

    def test_limit(self):
        write_submission(self.csv, [self.row] * 5)
        with self.assertRaisesRegex(ValueError, "Too many"):
            validate(self.csv, self.photos, [7])
