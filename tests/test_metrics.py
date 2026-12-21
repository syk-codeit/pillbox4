import unittest

from pycocotools.coco import COCO

from pillbox4.dataset import configuration
from pillbox4.metrics import competition_map


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.ref = COCO()
        self.ref.dataset = dict(
            info={},
            images=[dict(id=1)], categories=[dict(id=2), dict(id=3)],
            annotations=[dict(id=1, image_id=1, category_id=2, area=10000,
                              bbox=[0, 0, 100, 100], iscrowd=0)])
        self.ref.createIndex()
        self.thresholds = configuration()["evaluation"]["iou_thresholds"]

    def score(self, width):
        rows = [dict(image_id=1, category_id=2, score=.9, bbox=[0, 0, width, 100])]
        return competition_map(self.ref, rows, self.thresholds)

    def test_perfect(self):
        self.assertAlmostEqual(self.score(100), 1)

    def test_two_out_of_five_iou_thresholds(self):
        self.assertAlmostEqual(self.score(82), .4)

    def test_iou_below_minimum(self):
        self.assertEqual(self.score(74), 0)

    def test_no_detections(self):
        self.assertEqual(competition_map(self.ref, [], self.thresholds), 0)
