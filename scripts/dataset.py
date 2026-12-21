"""Read the official dataset and write reproducible run artifacts."""

import argparse
import hashlib
import json
import math
import os
import platform
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

COMPETITION = "ai-16-object-detection"
ARCHIVE_NAME = f"{COMPETITION}.zip"
SUBMISSION_NAME = "pillbox4_dummy_submission.csv"
CSV_FIELDS = (
    "annotation_id", "image_id", "category_id",
    "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score",
)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    width: int
    height: int


@dataclass(frozen=True)
class Box:
    category_id: int
    x: float
    y: float
    width: float
    height: float


@dataclass
class Dataset:
    train: dict[str, ImageRecord]
    test: dict[int, ImageRecord]
    categories: dict[int, str]
    boxes: dict[str, list[Box]]
    issues: Counter
    examples: dict[str, list[str]]


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temp:
        temporary = Path(temp.name)
        temp.write(data)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, data):
    write_atomic(path, (json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode())


def roots(parser: argparse.ArgumentParser, run: bool = True):
    parser.add_argument("--data-root", type=Path, required=True, help="Directory containing kaggle/ and datasets/")
    if run:
        parser.add_argument("--run-dir", type=Path, required=True, help="Directory for one run's output")


def layout(dataset_dir: Path) -> tuple[Path, Path, list[Path]]:
    candidates = [
        p for p in dataset_dir.rglob("train_images")
        if p.is_dir() and (p.parent / "test_images").is_dir()
    ]
    if len(candidates) != 1:
        raise ValueError(f"Expected one train_images/test_images pair under {dataset_dir}; found {len(candidates)}")
    train_dir, parent = candidates[0], candidates[0].parent
    annotation_path = parent / "train_annotations"
    annotations = (
        sorted(annotation_path.rglob("*.json"))
        if annotation_path.is_dir() else sorted(parent.glob("train_annotations*.json"))
    )
    if not annotations:
        raise ValueError(f"No train_annotations JSON found beside {train_dir}")
    test_dir = parent / "test_images"
    if not image_paths(train_dir) or not image_paths(test_dir):
        raise ValueError("The training or test image folder is empty")
    return train_dir, test_dir, annotations


def image_paths(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def record(path: Path) -> ImageRecord:
    with Image.open(path) as image:
        return ImageRecord(path, image.width, image.height)


def test_id(path: Path) -> int:
    digits = re.findall(r"[0-9]+", path.stem)
    if len(digits) != 1:
        raise ValueError(f"Ambiguous test image ID in {path.name}")
    return int(digits[0])


def test_records(folder: Path) -> dict[int, ImageRecord]:
    result = {}
    for path in image_paths(folder):
        key = test_id(path)
        if key in result:
            raise ValueError(f"Duplicate test image ID {key}: {result[key].path.name}, {path.name}")
        result[key] = record(path)
    return result


def prepared_test_records(data_root: Path) -> dict[int, ImageRecord]:
    folder = data_root / "datasets" / "test" / "images"
    records = test_records(folder)
    if len(records) != 842 or any(r.path != folder / f"{i}.png" for i, r in records.items()):
        raise ValueError(f"Expected 842 numbered PNGs in {folder}. Run scripts/prepare_dataset.py first.")
    return records


def valid_box(values, image: ImageRecord) -> bool:
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        return False
    if not all(type(value) in (float, int) and math.isfinite(value) for value in values):
        return False
    x, y, w, h = values
    return x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= image.width and y + h <= image.height


def load_dataset(data_root: Path) -> Dataset:
    train_dir, test_dir, annotations = layout(data_root / "kaggle")
    issues, examples = Counter(), defaultdict(list)
    train = {}
    categories = {}
    boxes = defaultdict(list)

    def issue(name, detail):
        issues[name] += 1
        if len(examples[name]) < 10:
            examples[name].append(detail)

    paths_by_name = defaultdict(list)
    for path in image_paths(train_dir):
        relative = path.relative_to(train_dir).as_posix()
        train[relative] = record(path)
        paths_by_name[path.name].append(relative)

    annotated_images = set()
    for path in annotations:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict) or any(
            not isinstance(payload.get(key), list) for key in ("images", "annotations", "categories")
        ):
            raise ValueError(f"{path.name} does not contain COCO images, annotations and categories")
        for cat in payload["categories"]:
            key = cat.get("id")
            if type(key) is not int:
                issue("invalid_category_id", f"{path.name}: {key}")
                continue
            label = str(cat.get("name") or f"class {key}")
            if key in categories and categories[key] != label:
                issue("inconsistent_category_name", f"{key}: {categories[key]} / {label}")
            categories.setdefault(key, label)

        image_keys = {}
        seen_image_ids = set()
        for item in payload["images"]:
            key = item.get("id")
            if type(key) is not int:
                issue("invalid_annotation_image_id", f"{path.name}: {key}")
                continue
            if key in seen_image_ids:
                image_keys.pop(key, None)
                issue("duplicate_annotation_image_id", f"{path.name}: {key}")
                continue
            seen_image_ids.add(key)
            filename = str(item.get("file_name") or "").replace("\\", "/")
            matches = paths_by_name[filename.rsplit("/", 1)[-1]]
            relative = filename if filename in train else (matches[0] if len(matches) == 1 else None)
            if relative is None:
                issue("missing_or_ambiguous_train_image", f"{path.name}: {filename}")
                continue
            image_keys[key] = relative
            annotated_images.add(relative)
            image = train[relative]
            if (item.get("width"), item.get("height")) != (image.width, image.height):
                issue("annotation_image_size_mismatch", relative)

        seen_box_ids = set()
        # Duplicate IDs are reported. Each valid geometry contributes at most once.
        seen_geometry = set()
        for ann in payload["annotations"]:
            key = ann.get("id")
            if type(key) is int:
                if key in seen_box_ids:
                    issue("duplicate_annotation_id", f"{path.name}: {key}")
                seen_box_ids.add(key)
            else:
                issue("invalid_annotation_id", f"{path.name}: {key}")
            relative = image_keys.get(ann.get("image_id"))
            if relative is None:
                issue("unknown_box_image", f"{path.name}: {ann.get('image_id')}")
                continue
            category = ann.get("category_id")
            if type(category) is not int or category not in categories:
                issue("unknown_box_category", f"{relative}: {category}")
                continue
            if ann.get("ignore") == 1 or ann.get("iscrowd") == 1:
                issue("ignored_or_crowd_box", f"{relative}: {key}")
                continue
            bbox = ann.get("bbox")
            if not valid_box(bbox, train[relative]):
                issue("invalid_box", f"{relative}: {bbox}")
                continue
            geometry = relative, category, *bbox
            if geometry in seen_geometry:
                issue("duplicate_box_geometry", f"{relative}: {key}")
                continue
            seen_geometry.add(geometry)
            boxes[relative].append(Box(category, *bbox))

    for relative in sorted(set(train) - annotated_images):
        issue("train_image_without_annotation_record", relative)
    test = prepared_test_records(data_root)
    if set(test) != {test_id(path) for path in image_paths(test_dir)}:
        raise ValueError("Prepared test IDs differ from the official test set")
    return Dataset(train, test, categories, dict(boxes), issues, dict(examples))


def environment(data_root: Path, run_dir: Path, source_revision: str):
    archive = data_root / "kaggle" / ARCHIVE_NAME
    write_json(run_dir / "environment.json", {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: version(name) for name in ("kaggle", "kagglesdk", "Pillow", "six")},
        "source_revision": source_revision,
        "archive_sha256": digest(archive) if archive.is_file() else None,
    })
