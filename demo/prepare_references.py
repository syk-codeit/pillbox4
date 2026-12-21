import argparse
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image

from pillbox4.dataset import DEFAULT_ROOT, load_dataset


def main():
    parser = argparse.ArgumentParser(description="Prepare reference crops from the reviewed min80 validation set")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    folder, classes, data = load_dataset(args.data_root, "min80")
    images = {image["id"]: image for image in data["images"]}
    by_class = defaultdict(list)
    for annotation in data["annotations"]:
        by_class[annotation["category_id"]].append(annotation)

    if set(by_class) != set(classes):
        raise ValueError("Expected a validation example for each min80 class")
    args.output.mkdir(parents=True)
    entries = {}
    for category, annotations in sorted(by_class.items()):
        chosen = max(annotations, key=lambda item: (
            min(item["bbox"][2:]),
            -item["image_id"],
        ))
        source = images[chosen["image_id"]]
        path = folder / "images" / "val" / source["file_name"]
        with Image.open(path) as photo:
            if photo.size != (source["width"], source["height"]):
                raise ValueError(f"Unexpected source size: {path}")
            x, y, w, h = map(round, chosen["bbox"])
            bounds = max(0, x), max(0, y), min(photo.width, x + w), min(photo.height, y + h)
            if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
                raise ValueError(f"Invalid reference bounds: {category}")
            thumb = photo.crop(bounds).convert("RGB")
            thumb.thumbnail((320, 320))
            target = args.output / f"{category}.webp"
            thumb.save(target, "WEBP", quality=88)
        with Image.open(target) as checked:
            checked.load()
        entries[str(category)] = {"image_id": chosen["image_id"], "bbox": chosen["bbox"]}

    (args.output / "manifest.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(entries)} reference crops")


if __name__ == "__main__":
    main()
