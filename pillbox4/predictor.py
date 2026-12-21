"""Shared YOLO inference with separate candidate selection for evaluation and submissions."""

import math
from pathlib import Path

from .dataset import read_json


def ranked_candidates(boxes, shape, classes):
    height, width = shape
    candidates = []
    for x1, y1, x2, y2, score, cls in boxes:
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2, score, cls)):
            continue
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
                and 0 <= score <= 1 and cls == int(cls) and 0 <= cls < len(classes)):
            continue
        candidates.append(dict(category_id=classes[int(cls)], bbox=[x1, y1, x2 - x1, y2 - y1], score=score))
    candidates.sort(key=lambda item: -item["score"])
    return candidates


def select(boxes, shape, classes, config):
    candidates = ranked_candidates(boxes, shape, classes)
    selected = [item for item in candidates if item["score"] >= config["conf"]][:config["max_pills"]]
    return selected or candidates[:1], bool(candidates and not selected)


def load_model(weights, expected=None):
    from ultralytics import YOLO

    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(str(weights))
    classes = [int(model.names[i]) for i in range(len(model.names))]
    mapping = weights.with_name("class_map.json")
    if len(set(classes)) != len(classes) or (expected is not None and classes != expected):
        raise ValueError("Model class order mismatch")
    if mapping.exists() and classes != read_json(mapping):
        raise ValueError("Checkpoint differs from class_map.json")
    return model, classes


def infer(model, source, config, device, *, fallback=False):
    """Stream detections from a path or in-memory image before applying output-specific rules."""
    return model.predict(source=source, stream=True, device=device, verbose=False,
                         imgsz=config["imgsz"], batch=config["batch"],
                         conf=config["fallback_conf"] if fallback else config["conf"],
                         max_det=config["max_det"])


def predict(model, source, classes, config, device, *, numeric=True):
    from .official import image_paths

    def key(path):
        return int(path.stem) if numeric else path.name

    paths = image_paths(source) if source.is_dir() else [source]
    expected = {key(p) for p in paths}
    if not expected or len(expected) != len(paths):
        raise ValueError("Expected a nonempty input with unique image IDs")
    processed, rows, missing, fallback = set(), [], [], []
    results = infer(model, str(source), config, device, fallback=True)
    for result in results:
        image_id = key(Path(result.path))
        if image_id in processed:
            raise ValueError(f"Duplicate inference result for {image_id}")
        processed.add(image_id)
        selected, used = select(result.boxes.data.cpu().tolist(), result.orig_shape, classes, config)
        if used:
            fallback.append(image_id)
        if not selected:
            missing.append(image_id)
        rows.extend(dict(image_id=image_id, **item) for item in selected)
    if processed != expected:
        raise ValueError(f"Unexpected prediction coverage: {processed ^ expected}")
    rows.sort(key=lambda row: (row["image_id"], -row["score"]))
    return rows, dict(image_count=len(processed), missing_ids=sorted(missing),
                      fallback_ids=sorted(fallback), prediction_count=len(rows))
