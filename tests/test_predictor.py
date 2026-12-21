import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from pillbox4.dataset import configuration
from pillbox4.predictor import predict, select


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = configuration()["inference"]

    def choose(self, scores):
        return select([[1, 1, 10, 9, s, 1] for s in scores], (10, 12), [7, 42], self.cfg)

    def test_threshold_order_and_class_mapping(self):
        rows, used = self.choose([0.03, 0.05, 0.83])
        self.assertFalse(used)
        self.assertEqual([r["score"] for r in rows], [0.83, 0.05])
        self.assertEqual(rows[0]["category_id"], 42)
        self.assertEqual(rows[0]["bbox"], [1, 1, 9, 8])

    def test_limit(self):
        rows, _ = self.choose([0.8, 0.1, 0.3, 0.9, 0.2])
        self.assertEqual([r["score"] for r in rows], [0.9, 0.8, 0.3, 0.2])

    def test_fallback(self):
        rows, used = self.choose([0.01, 0.04])
        self.assertTrue(used)
        self.assertEqual([r["score"] for r in rows], [0.04])

    def test_invalid_candidates(self):
        invalid = [[0, 0, 11, 7, 0.9, 0], [0, 0, 8, 7, 0.9, 4], [2, 1, 2, 4, 0.8, 0]]
        self.assertEqual(select(invalid, (10, 10), [9], self.cfg), ([], False))
        self.assertEqual(self.choose([float("nan")]), ([], False))

    def test_non_numeric_photo(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "my-photo.jpg"
            boxes = SimpleNamespace(data=SimpleNamespace(cpu=lambda: SimpleNamespace(
                tolist=lambda: [[0, 0, 3, 4, .5, 0]])))
            result = SimpleNamespace(path=path, orig_shape=(8, 10), boxes=boxes)
            model = SimpleNamespace(predict=lambda **kwargs: iter([result]))
            rows, _ = predict(model, path, [19], self.cfg, "cpu", numeric=False)
            self.assertEqual(rows[0]["image_id"], "my-photo.jpg")
