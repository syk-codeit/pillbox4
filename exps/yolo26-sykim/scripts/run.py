"""Train a reviewed PillBox4 input and score the declared checkpoint roles."""

import argparse
import csv
import math
import random
import shutil
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import yaml
from pycocotools.coco import COCO
from ultralytics import YOLO, __version__, settings
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import strip_optimizer

from metrics import competition_map, write_submission
from prepare import digest as sha256, read_json, save_json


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


class ValidationFP32Trainer(DetectionTrainer):
    def validate(self):
        amp = self.amp
        try:
            # The pinned validator reads trainer.amp to select validation autocast.
            self.amp = False
            return super().validate()
        finally:
            self.amp = amp


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_validation(data, spec, classes):
    sets = {}
    for name, entry in spec.items():
        reference = data / entry["reference"]
        require(sha256(reference) == entry["sha256"], f"Changed validation reference: {name}")
        coco = COCO(str(reference))
        images = data / entry["images"]
        require({int(path.stem) for path in images.glob("*.png")} == set(coco.imgs)
                and len(coco.imgs) == entry["count"] and set(coco.cats) == set(classes)
                and len({a["category_id"] for a in coco.anns.values()}) == entry["present_classes"],
                f"Unexpected photos or classes: {name}")
        sets[name] = (coco, images, entry)
    return sets


def evaluate(weight, validation, classes, inference):
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            model = YOLO(str(weight))
            require([str(model.names[i]) for i in range(len(model.names))] == list(map(str, classes)),
                    "Checkpoint class order differs from the fixed class map")
            scores, results = {}, {}
            for name, (reference, images, entry) in validation.items():
                rows, coverage = predictions(model, images, classes, inference)
                require(coverage["image_count"] == entry["count"]
                        and model.predictor.dataset.bs == inference["batch"], f"Batch or coverage changed: {name}")
                score = competition_map(reference, rows)
                require(0.0 <= score <= 1.0, f"Invalid COCO score: {name}")
                scores[name] = {"map": score, "reference_sha256": entry["sha256"],
                                "classes": entry["present_classes"], "inference_batch": inference["batch"], **coverage}
                results[name] = rows
            del model
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    return scores, results


def train_one(data, output, config):
    args = config["train_args"]
    weights = data / "weights.pt"
    require(sha256(weights) == config["weights_sha256"], "Changed initial weights")
    classes = read_json(data / "class_map.json")
    require(len(classes) == len(set(classes)) == config["class_count"], "Unexpected class map")
    require(len(list((data / "images/train").glob("*.png"))) == config["train_count"], "Incorrect training count")
    require(sha256(data / "input-checksums.json") == config["manifest_sha256"], "Changed dataset manifest")
    validation = load_validation(data, config["validation"], classes)
    dataset_yaml = output / "dataset.yaml"
    dataset_yaml.write_text(yaml.safe_dump({"path": str(data), "train": "images/train", "val": "images/val",
                                            "names": list(map(str, classes))}))
    internal = {"internal": validation["internal"]}
    best = {}
    applied, history = {}, []
    runtime = {}
    final = output / "final.pt"

    def verify_args(trainer):
        for key, expected in args.items():
            actual = getattr(trainer.args, key)
            require(str(actual) == str(expected) if key == "device" else actual == expected,
                    f"Effective {key}={actual!r} differs from {expected!r}")
            applied[key] = actual
        runtime.update(train_batch=trainer.train_loader.batch_size,
                       native_validation_batch=trainer.test_loader.batch_size,
                       train_batches_per_epoch=len(trainer.train_loader))
        require(runtime["train_batch"] == 16 and runtime["native_validation_batch"] == 32,
                f"Unexpected batches: {runtime}")

    def record(trainer):
        epoch = int(trainer.epoch) + 1
        require(trainer.ema.updates > 0 and epoch == len(history) + 1, "Training or epoch history is incomplete")
        metrics, _ = evaluate(trainer.last, internal, classes, config["inference"])
        score = metrics["internal"]["map"]
        history.append({"epoch": epoch, "scores": {"internal": score}})
        # Strict comparison keeps the first epoch in a tie.
        if not best or score > best["map"]:
            shutil.copyfile(trainer.last, output / "best.pt")
            best.update(epoch=epoch, map=score)
        save_json(output / "epoch-validation.json", history)
        if epoch == args["epochs"]:
            shutil.copyfile(trainer.last, final)
        print(f"{config['dataset']} {epoch}/{args['epochs']} mAP@0.75:0.95={score:.6f}", flush=True)

    model = YOLO(str(weights))
    model.add_callback("on_train_start", verify_args)
    model.add_callback("on_model_save", record)
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    model.train(trainer=ValidationFP32Trainer, data=str(dataset_yaml), project=str(output),
                name="training", exist_ok=True, **args)
    del model
    torch.cuda.empty_cache()
    elapsed = monotonic() - start
    peak_mib = round(torch.cuda.max_memory_reserved() / 1024**2)
    with (output / "training/results.csv").open(newline="") as stream:
        losses = list(csv.DictReader(stream))
    fields = [f"{split}/{loss}_loss" for split in ("train", "val") for loss in ("box", "cls", "l1")]
    require([int(r["epoch"]) for r in losses] == [r["epoch"] for r in history] == list(range(1, args["epochs"] + 1)),
            "Epoch and validation logs disagree")
    invalid = [(row["epoch"], field) for row in losses for field in fields if not math.isfinite(float(row[field]))]
    require(not invalid, f"Nonfinite loss values (epoch, field): {invalid[:12]}")

    def rescore(path, expected, prefix):
        strip_optimizer(path)
        scores, rows = evaluate(path, validation, classes, config["inference"])
        require(abs(expected - scores["internal"]["map"]) <= 1e-6,
                f"Saved weights did not reproduce the internal score: {path}")
        for name, values in rows.items():
            save_json(output / f"predictions-{prefix}{name}.json", values)
        return scores

    scores = rescore(final, history[-1]["scores"]["internal"], "")
    best["scores"] = rescore(output / "best.pt", best["map"], "selected-internal-")
    best["sha256"] = sha256(output / "best.pt")
    shutil.copyfile(output / "best.pt", output / "selected-internal.pt")
    report = {"name": config["name"], "dataset": config["dataset"], "model": config["model"], "epoch": args["epochs"],
              "train_args": applied, "weights_sha256": config["weights_sha256"], "final_sha256": sha256(final),
              "elapsed_seconds": elapsed, "peak_mib": peak_mib, "device": torch.cuda.get_device_name(),
              "ultralytics": __version__, "torch": str(torch.__version__), "validation_precision": "fp32",
              "scores": scores, "selected": {"internal": best}, "dataset_manifest_sha256": config["manifest_sha256"], **runtime}
    save_json(output / "report.json", report)
    print(f"Best epoch {best['epoch']}: {best['map']:.6f}", flush=True)


def infer(data, output, plan):
    weights = data / "weights.pt"
    require(sha256(weights) == plan["checkpoint_sha256"], "Unexpected Best checkpoint")
    classes = read_json(data / "class_map.json")
    model = YOLO(str(weights))
    require([str(model.names[i]) for i in range(len(model.names))] == list(map(str, classes)),
            "Checkpoint class order differs from the class map")
    rows, coverage = predictions(model, data / "images", classes, plan["inference"])
    require(coverage["image_count"] == 842 and not coverage["missing_ids"], "Incomplete test predictions")
    csv_path = output / plan["filename"]
    write_submission(csv_path, rows)
    save_json(output / "inference.json", {**plan, **coverage, "csv_sha256": sha256(csv_path)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = read_json(args.plan)
    require(torch.cuda.is_available(), "CUDA is required")
    settings.update({"sync": False})
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    if plan["kind"] == "infer":
        require(not (output / plan["filename"]).exists() and not (output / "inference.json").exists(),
                "Use a fresh inference output")
        infer(args.data.resolve(), output, plan)
    else:
        require(plan["kind"] == "train" and not (output / "training").exists(), "Expected a fresh training job")
        train_one(args.data.resolve(), output, plan)


if __name__ == "__main__":
    main()
