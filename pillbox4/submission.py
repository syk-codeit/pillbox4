"""Write and validate competition detections."""

import csv
import math
from collections import Counter
from pathlib import Path

from .official import CSV_FIELDS, valid_box


def write_submission(path, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_FIELDS)
        for number, row in enumerate(rows, 1):
            writer.writerow((number, row["image_id"], row["category_id"], *row["bbox"], row["score"]))


def validate(path: Path, images, categories, dummy=False):
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != CSV_FIELDS:
            raise ValueError(f"Expected CSV header {','.join(CSV_FIELDS)}")
        annotation_ids = set()
        image_counts = Counter()
        for line, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV row {line}")
            try:
                annotation_id = int(row["annotation_id"])
                image_id = int(row["image_id"])
                category_id = int(row["category_id"])
                box = tuple(float(row[key]) for key in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
                score = float(row["score"])
            except ValueError as error:
                raise ValueError(f"Invalid numeric value on CSV row {line}") from error
            if annotation_id in annotation_ids:
                raise ValueError(f"Duplicate annotation_id {annotation_id}")
            annotation_ids.add(annotation_id)
            if image_id not in images or category_id not in categories:
                raise ValueError(f"Unknown image or class on CSV row {line}")
            if not valid_box(box, images[image_id]) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Invalid box or score on CSV row {line}")
            image_counts[image_id] += 1
            if image_counts[image_id] > (1 if dummy else 4):
                raise ValueError(f"Too many predictions for image {image_id}")
        missing = set(images) - image_counts.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} test image IDs: {sorted(missing)[:8]}")
    return len(annotation_ids)
