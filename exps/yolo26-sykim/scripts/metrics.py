"""COCO precision over IoU 0.75, 0.80, 0.85, 0.90 and 0.95."""

import csv
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
from pycocotools.cocoeval import COCOeval


def competition_map(reference, rows):
    if not rows:
        return 0.0
    with redirect_stdout(StringIO()):
        detections = reference.loadRes([row.copy() for row in rows])
        evaluator = COCOeval(reference, detections, "bbox")
        evaluator.params.iouThrs = np.linspace(0.75, 0.95, 5)
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval["precision"][:, :, :, 0, -1]
    valid = precision[precision >= 0]
    if valid.size == 0:
        raise ValueError("Validation returned no evaluable categories")
    return float(valid.mean())


CSV_FIELDS = ("annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score")


def write_submission(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_FIELDS)
        for number, row in enumerate(rows, 1):
            writer.writerow((number, row["image_id"], row["category_id"], *row["bbox"], row["score"]))
