"""Convert the official training set and record a reproducible grouped split."""

import argparse
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from dataset import digest, layout, load_dataset, write_atomic, write_json

EXCLUDED = {
    16: "missing_box", 193: "missing_box", 783: "missing_box", 1258: "missing_box",
    1267: "missing_box", 1383: "missing_box", 1405: "missing_box", 1432: "missing_box",
    239: "box_outside_image", 208: "conflicting_box_labels",
    907: "conflicting_box_labels", 1228: "conflicting_box_labels",
}


def grouped_split(groups, labels, seed):
    """Find a 44-image validation split that preserves training class coverage."""
    group_keys = sorted(groups)
    class_counts = Counter(category for classes in labels.values() for category in classes)
    rng = random.Random(seed)
    best = None
    for _ in range(4000):
        candidates = group_keys[:]
        rng.shuffle(candidates)
        validation = []
        remaining = 44
        for key in candidates:
            group = groups[key]
            if len(group) <= remaining:
                validation.extend(group)
                remaining -= len(group)
            if not remaining:
                break
        if remaining:
            continue
        counts = Counter(category for name in validation for category in labels[name])
        if any(count == class_counts[category] for category, count in counts.items()):
            continue
        if best is None or len(counts) > best[0]:
            best = len(counts), sorted(validation)
    if best is None:
        raise ValueError("Could not create a grouped split with full training class coverage")
    return best[1]


def prepare(data_root, output):
    dataset = load_dataset(data_root)
    if (len(dataset.train), len(dataset.test)) != (232, 842):
        raise ValueError("Expected the official 232 train and 842 test images")
    _, _, sources = layout(data_root / "kaggle")
    official_ids = {}
    for source in sources:
        for image in json.loads(source.read_text(encoding="utf-8-sig"))["images"]:
            name = Path(image["file_name"]).name
            image_id = image["id"]
            if official_ids.setdefault(name, image_id) != image_id:
                raise ValueError(f"Conflicting official IDs for {name}")

    groups = defaultdict(list)
    labels = {}
    excluded = {}
    for relative, image in sorted(dataset.train.items()):
        image_id = official_ids[image.path.name]
        if image_id in EXCLUDED:
            excluded[image_id] = {"file": relative, "reason": EXCLUDED[image_id]}
            continue
        pills = image.path.stem.split("_", 1)[0].removeprefix("K-").split("-")
        group = tuple(sorted(pills))
        boxes = dataset.boxes.get(relative, [])
        if len(boxes) != len(pills):
            raise ValueError(f"Image {image_id}: expected {len(pills)} labels, found {len(boxes)}")
        labels[relative] = {box.category_id for box in boxes}
        groups[group].append(relative)
    if len(labels) != 220 or excluded.keys() != EXCLUDED.keys():
        raise ValueError("Dataset no longer matches the audited 12 exclusions")

    validation = grouped_split(groups, labels, seed=42)
    training = sorted(labels.keys() - set(validation))
    categories = sorted({category for name in training for category in labels[name]})
    indices = {category: i for i, category in enumerate(categories)}
    write_json(output / "class_map.json", categories)
    write_json(output / "split.json", {
        "train": training, "validation": validation, "excluded": excluded, "seed": 42,
        "archive_sha256": digest(data_root / "ai-16-object-detection.zip"),
    })

    records = []
    annotations = []
    for split, names in (("train", training), ("val", validation)):
        for name in names:
            image = dataset.train[name]
            image_id = official_ids[image.path.name]
            target = output / "images" / split / f"{image_id}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(image.path, target)
            rows = []
            if split == "val":
                records.append({"id": image_id, "file_name": target.name,
                                "width": image.width, "height": image.height})
            for box in dataset.boxes[name]:
                rows.append(
                    f"{indices[box.category_id]} {(box.x + box.width / 2) / image.width:.10f} "
                    f"{(box.y + box.height / 2) / image.height:.10f} "
                    f"{box.width / image.width:.10f} {box.height / image.height:.10f}"
                )
                if split == "val":
                    annotations.append({
                        "id": len(annotations) + 1, "image_id": image_id,
                        "category_id": box.category_id, "bbox": [box.x, box.y, box.width, box.height],
                        "area": box.width * box.height, "iscrowd": 0,
                    })
            write_atomic(output / "labels" / split / f"{image_id}.txt", ("\n".join(rows) + "\n").encode())
    write_json(output / "validation.json", {
        "info": {}, "images": records, "annotations": annotations,
        "categories": [{"id": value, "name": str(value)} for value in categories],
    })
    print(f"Prepared {len(training)} train / {len(validation)} validation / {len(categories)} classes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    with TemporaryDirectory(dir=args.output.parent, prefix=".yolo-") as work:
        staged = Path(work) / "dataset"
        prepare(args.data_root, staged)
        staged.rename(args.output)
