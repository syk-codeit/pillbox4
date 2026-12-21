"""COCO precision over IoU 0.75, 0.80, 0.85, 0.90 and 0.95."""

from contextlib import redirect_stdout
from io import StringIO

import numpy as np
from pycocotools.cocoeval import COCOeval


def competition_map(reference, rows, thresholds):
    if not rows:
        return 0.0
    with redirect_stdout(StringIO()):
        detections = reference.loadRes([row.copy() for row in rows])
        evaluator = COCOeval(reference, detections, "bbox")
        evaluator.params.iouThrs = np.asarray(thresholds, dtype=float)
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval["precision"][:, :, :, 0, -1]
    valid = precision[precision >= 0]
    if valid.size == 0:
        raise ValueError("Validation returned no evaluable categories")
    return float(valid.mean())


def evaluate(weights, folder, reference, cfg, device, expected=None):
    from .predictor import load_model

    model, classes = load_model(weights, expected, model_name=cfg["model"]["name"])
    return validate_model(model, classes, folder, reference, cfg, device)


def validate_model(model, classes, folder, reference, cfg, device):
    from pycocotools.coco import COCO
    from .predictor import predict

    ids = {a["id"] for a in reference["categories"]}
    if not ids.issubset(classes):
        raise ValueError("The model does not cover the requested validation classes")
    coco = COCO()
    coco.dataset = dict(reference, categories=[dict(id=i, name=str(i)) for i in classes])
    coco.createIndex()
    rows, coverage = predict(model, folder / "images/val", classes, cfg["inference"], device)
    if coverage["image_count"] != len(coco.imgs):
        raise ValueError("Incomplete validation")
    score = competition_map(coco, rows, cfg["evaluation"]["iou_thresholds"])
    if not 0 <= score <= 1:
        raise ValueError("Invalid evaluation result")
    return dict(map=score, **coverage), rows
