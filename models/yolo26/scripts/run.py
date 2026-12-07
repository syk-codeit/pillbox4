"""Train, evaluate, or infer with the pinned YOLO26 runtime."""

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import torch
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO, __version__, settings

MODELS = ("yolo26n", "yolo26s", "yolo26m", "yolo26x")
DEFAULT_MODEL = "yolo26m"

CSV_FIELDS = ("annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score")


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def predictions(model, images, category_ids, config):
    paths = sorted(images.glob("*.png"))
    if not paths:
        raise ValueError(f"No PNG images in {images}")
    expected = {int(path.stem) for path in paths}
    if len(expected) != len(paths):
        raise ValueError(f"Duplicate numeric image IDs in {images}")
    processed = set()
    options = dict(imgsz=config["imgsz"], device=0, max_det=20, verbose=False)
    results = model.predict(source=str(images), stream=True,
                            batch=config["batch"], conf=config["fallback_conf"], **options)
    rows = []
    missing = []
    fallback = []
    for result in results:
        image_id = int(Path(result.path).stem)
        if image_id in processed:
            raise ValueError(f"Duplicate inference result for {image_id}")
        processed.add(image_id)
        height, width = result.orig_shape
        candidates = []
        for x1, y1, x2, y2, score, cls in result.boxes.data.cpu().tolist():
            if not all(math.isfinite(value) for value in (x1, y1, x2, y2, score, cls)):
                continue
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
                    and 0 <= score <= 1 and cls == int(cls) and 0 <= cls < len(category_ids)):
                continue
            candidates.append({"image_id": image_id, "category_id": category_ids[int(cls)],
                               "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score})
        candidates.sort(key=lambda item: -item["score"])
        selected = [item for item in candidates if item["score"] >= config["conf"]][:4]
        if not selected and candidates:
            selected = candidates[:1]
            fallback.append(image_id)
        if not selected:
            missing.append(image_id)
        rows.extend(selected)
    if processed != expected:
        raise ValueError(f"Inference processed unexpected image IDs: {sorted(processed ^ expected)}")
    return sorted(rows, key=lambda row: (row["image_id"], -row["score"])), {
        "image_count": len(processed), "missing_ids": sorted(missing), "fallback_ids": sorted(fallback),
        "prediction_count": len(rows),
    }


def competition_map(reference, rows):
    if not rows:
        return 0.0
    with redirect_stdout(StringIO()):
        detections = reference.loadRes(rows)
        evaluator = COCOeval(reference, detections, "bbox")
        evaluator.params.iouThrs = np.linspace(0.75, 0.95, 5)
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval["precision"][:, :, :, 0, -1]
    valid = precision[precision >= 0]
    if valid.size == 0:
        raise ValueError("Validation returned no evaluable categories")
    return float(valid.mean())


def train(data, weights, output, config, smoke, model_name):
    if (output / "training").exists():
        raise ValueError(f"Use a fresh training directory: {output}")
    classes = read_json(data / "class_map.json")
    with tempfile.TemporaryDirectory() as temporary:
        dataset_yaml = Path(temporary) / "dataset.yaml"
        dataset_yaml.write_text(yaml.safe_dump({
            "path": str(data.resolve()), "train": "images/train", "val": "images/val",
            "names": [str(category) for category in classes],
        }))
        torch.cuda.reset_peak_memory_stats()
        trained = YOLO(str(weights))
        trained.train(data=str(dataset_yaml), project=str(output), name="training", exist_ok=True,
                      imgsz=config["imgsz"], batch=config["batch"], device=0, workers=2, seed=config["seed"],
                      epochs=1 if smoke else config["epochs"], patience=0 if smoke else config["patience"],
                      amp=True, plots=False, save_period=-1 if smoke else 10, val=True,
                      optimizer="AdamW", lr0=0.001)
        del trained
    torch.cuda.empty_cache()
    peak = round(torch.cuda.max_memory_reserved() / 1024**2)
    checkpoints = output / "training" / "weights"
    candidates = [checkpoints / "best.pt", checkpoints / "last.pt", *sorted(checkpoints.glob("epoch*.pt"))]
    reference = COCO(str(data / "validation.json"))
    reports = []
    seen = set()
    for checkpoint in candidates:
        if not checkpoint.is_file():
            continue
        checksum = sha256(checkpoint)
        if checksum in seen:
            continue
        seen.add(checksum)
        model = YOLO(str(checkpoint))
        rows, coverage = predictions(model, data / "images" / "val", classes, config)
        del model
        reports.append({"checkpoint": checkpoint.name, "mAP75_95": competition_map(reference, rows),
                        "sha256": checksum, **coverage})
    if not reports:
        raise RuntimeError("No training checkpoints found")
    best = max(reports, key=lambda report: report["mAP75_95"])
    shutil.copyfile(checkpoints / best["checkpoint"], output / "selected.pt")
    for intermediate in checkpoints.glob("epoch*.pt"):
        intermediate.unlink()
    save_json(output / "validation_metrics.json", {
        "selected": best, "candidates": reports, "training_peak_reserved_mib": peak,
        "checkpoint_sha256": sha256(output / "selected.pt"), "initial_weights_sha256": sha256(weights),
        "config": config, "smoke": smoke, "model": model_name,
    })
    print(f"Selected {best['checkpoint']} mAP@.75:.95={best['mAP75_95']:.6f}, training peak={peak} MiB")


def infer(data, weights, output, config, model_name):
    category_ids = read_json(data / "class_map.json")
    model = YOLO(str(weights))
    if [str(model.names[i]) for i in range(len(model.names))] != list(map(str, category_ids)):
        raise ValueError("Checkpoint names do not match the ordered official category mapping")
    rows, report = predictions(model, data / "images", category_ids, config)
    report.update(checkpoint_sha256=sha256(weights), config=config, model=model_name)
    save_json(output / "inference.json", report)
    if report["missing_ids"] or report["image_count"] != 842:
        raise ValueError(f"Incomplete official test predictions: {report}")
    destination = output / f"pillbox4_{model_name}_submission.csv"
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_FIELDS)
        for number, row in enumerate(rows, 1):
            writer.writerow((number, row["image_id"], row["category_id"], *row["bbox"], row["score"]))
    print(f"Wrote {len(rows)} detections for {report['image_count']} official test images")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "train", "infer"))
    parser.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.json")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    settings.update({"sync": False})
    save_json(args.output / "runtime.json", {
        "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "ultralytics": __version__, "model": args.model,
        "packages": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines(),
    })
    config = read_json(args.config)
    if args.action == "infer":
        infer(args.data, args.weights, args.output, config, args.model)
    else:
        train(args.data, args.weights, args.output, config, smoke=args.action == "smoke", model_name=args.model)


if __name__ == "__main__":
    main()
