"""Read-only class checks and same-combination reference photos for the review page."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import re


def expected_classes(filename):
    combination = Path(filename).stem.split("_", 1)[0]
    if not re.fullmatch(r"K-[0-9]+(?:-[0-9]+)*", combination):
        return None
    return Counter(int(code) for code in combination.split("-")[1:])


def combination_key(classes):
    return tuple(sorted(classes.items()))


def reference_boxes(image, annotations, expected):
    if Counter(box["category_id"] for box in annotations) != expected:
        return None
    boxes = []
    coordinates = set()
    for annotation in annotations:
        x, y, width, height = annotation["bbox"]
        bounds = x, y, x + width, y + height
        if not (0 <= x < bounds[2] <= image["width"] and 0 <= y < bounds[3] <= image["height"]):
            return None
        if bounds in coordinates:
            return None
        coordinates.add(bounds)
        boxes.append([annotation["category_id"], *bounds])
    return sorted(boxes)


class ReviewReferences:
    def __init__(self, data_root, review_images):
        self.expected = {
            image_id: expected_classes(image["file_name"]) for image_id, image in review_images.items()
        }
        self.references = {}
        self.files = {}
        sources = list((data_root / "kaggle").glob("*/train_annotations"))
        if len(sources) != 1:
            return
        source = sources[0]
        image_root = source.parent / "train_images"
        review_ids = {int(image_id) for image_id in review_images}
        wanted = {combination_key(expected) for expected in self.expected.values() if expected}
        candidates = {}
        annotations = defaultdict(dict)
        records = []
        for path in sorted(source.rglob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            records.append(record)
            for image in record["images"]:
                image_id = image["id"]
                filename = image["file_name"]
                if image_id in review_ids or Path(filename).name != filename or not filename.endswith(".png"):
                    continue
                expected = expected_classes(filename)
                if expected and combination_key(expected) in wanted and (image_root / filename).is_file():
                    candidates[image_id] = (image, expected)

        for record in records:
            for box in record["annotations"]:
                if box["image_id"] in candidates:
                    annotations[box["image_id"]][box["id"]] = box

        references = defaultdict(list)
        for image_id, (image, expected) in candidates.items():
            boxes = reference_boxes(image, annotations[image_id].values(), expected)
            if boxes is not None:
                references[combination_key(expected)].append((image, boxes))

        for image_id, expected in self.expected.items():
            matches = references.get(combination_key(expected)) if expected else None
            if matches:
                image, boxes = min(matches, key=lambda match: (abs(match[0]["id"] - int(image_id)), match[0]["id"]))
                reference_id = str(image["id"])
                self.references[image_id] = {
                    "id": reference_id, "width": image["width"], "height": image["height"], "boxes": boxes,
                }
                self.files[reference_id] = image_root / image["file_name"]

    def assistance(self, row):
        expected = self.expected[row["id"]]
        observed = Counter(box[0] for box in row["after"])
        coordinates = defaultdict(set)
        for category, *bounds in row["after"]:
            coordinates[tuple(bounds)].add(category)
        return {
            "classes": [
                {"id": category, "expected": expected[category], "saved": observed[category]}
                for category in sorted(expected.keys() | observed.keys())
            ] if expected is not None else [],
            "conflicts": [
                {"bounds": bounds, "classes": sorted(categories)}
                for bounds, categories in coordinates.items() if len(categories) > 1
            ],
            "reference": self.references.get(row["id"]),
        }
