import unittest

from pillbox4.dataset import check_splits, configuration


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.spec = {"train": 1, "val": 1}
        self.split = {"train": [1], "validation": [2], "image_provenance": {
            "1": {"group": [42, 101], "image_sha256": "a"},
            "2": {"group": [10, 101], "image_sha256": "b"},
        }}

    def test_distinct_photos_and_groups(self):
        check_splits(self.split, self.spec)

    def test_protect_group_in_any_order(self):
        self.split["image_provenance"]["2"]["group"] = [101, 42]
        with self.assertRaisesRegex(ValueError, "group"):
            check_splits(self.split, self.spec)

    def test_protect_duplicate_photo(self):
        self.split["image_provenance"]["2"]["image_sha256"] = "a"
        with self.assertRaisesRegex(ValueError, "image_sha256"):
            check_splits(self.split, self.spec)

    def test_overlapping_split(self):
        self.split["validation"] = [1]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            check_splits(self.split, self.spec)

    def test_configuration(self):
        self.assertEqual(configuration()["inference"]["fallback_conf"], 1e-6)
