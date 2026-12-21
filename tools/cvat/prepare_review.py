"""Stage the first PillBox4 review batch from read-only Kaggle data."""

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path


def load_review(data_root, cases_path):
    kaggle_root = data_root / "kaggle"
    sources = list(kaggle_root.glob("*/train_annotations"))
    if len(sources) != 1:
        raise ValueError("Expected one official train_annotations directory")
    source = sources[0]
    with cases_path.open(newline="", encoding="utf-8") as stream:
        cases = list(csv.DictReader(stream))
    case_ids = [int(case["image_id"]) for case in cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Duplicate image in review list")
    wanted = set(case_ids)
    images = {}
    annotations = defaultdict(dict)
    categories = {}
    for path in sorted(source.rglob("*.json")):
        coco = json.loads(path.read_text(encoding="utf-8-sig"))
        for category in coco["categories"]:
            key = category["id"]
            name = str(category["name"]).strip()
            if categories.setdefault(key, name) != name:
                raise ValueError("Conflicting name for category {}".format(key))
        for image in coco["images"]:
            key = image["id"]
            if key in wanted:
                identity = {field: image[field] for field in ("id", "file_name", "width", "height")}
                if images.setdefault(key, identity) != identity:
                    raise ValueError("Conflicting metadata for image {}".format(key))
        for box in coco["annotations"]:
            key = box["image_id"]
            if key in wanted:
                if annotations[key].setdefault(box["id"], box) != box:
                    raise ValueError("Conflicting annotation ID {}".format(box["id"]))
    if set(images) != wanted:
        raise ValueError("Missing image IDs: {}".format(sorted(wanted - set(images))))
    records = []
    for index, case in enumerate(cases, 1):
        image_id = int(case["image_id"])
        image = images[image_id]
        filename = image["file_name"]
        if Path(filename).name != filename:
            raise ValueError("Expected a flat Kaggle image name")
        image.update(
            {
                "issue": case["issue"],
                "upload_name": "{:02d}_{}.png".format(index, image_id),
                "boxes": [],
                "out_of_bounds": [],
            }
        )
        for box in sorted(annotations[image_id].values(), key=lambda item: item["id"]):
            x, y, width, height = box["bbox"]
            target = "boxes"
            if x < 0 or y < 0 or width <= 0 or height <= 0:
                target = "out_of_bounds"
            if x + width > image["width"] or y + height > image["height"]:
                target = "out_of_bounds"
            categories[box["category_id"]]
            image[target].append({field: box[field] for field in ("id", "category_id", "bbox")})
        records.append(image)
    return source.parent / "train_images", records, categories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    staging = args.work / "import"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        images, records, classes = load_review(args.data_root, Path(__file__).with_name("review_cases.csv"))
        for record in records:
            image = images / record["file_name"]
            target = staging / record["upload_name"]
            shutil.copyfile(image, target)
            record["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        data = {"images": records, "categories": classes}
        (staging / "manifest.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except Exception:
        shutil.rmtree(staging)
        raise
    print("{} images / {} classes / {} existing visible rectangles / {} out-of-bounds source labels".format(
        len(records), len(classes), sum(len(item["boxes"]) for item in records),
        sum(len(item["out_of_bounds"]) for item in records)
    ))


if __name__ == "__main__":
    main()
