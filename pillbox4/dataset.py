"""Reviewed splits, labels and shared file utilities."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml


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


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = Path.home() / "data/pillbox4"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


DATASETS = read_json(ROOT / "configs/datasets.json")


def configuration():
    cfg = yaml.safe_load((ROOT / "configs/yolo26n.yaml").read_text())
    if cfg["model"]["name"] != "yolo26n" or cfg["evaluation"]["precision"] != "fp32":
        raise ValueError("Expected YOLO26n and FP32 validation")
    return cfg


def dataset_dir(root, name):
    return root / "datasets" / DATASETS[name]["folder"]


def checked_metadata(folder, spec, filename):
    path = folder / filename
    if digest(path) != spec["sha256"][filename]:
        raise ValueError(f"Changed dataset metadata: {path}")
    return read_json(path)


def check_splits(split, spec):
    train, val = split["train"], split["validation"]
    if len(set(train)) != len(train) or len(set(val)) != len(val) or set(train) & set(val):
        raise ValueError("Duplicate or overlapping image IDs")
    if (len(train), len(val)) != (spec["train"], spec["val"]):
        raise ValueError("Unexpected split sizes")
    rows = split["image_provenance"]
    for key in ("group", "image_sha256"):
        def values(ids):
            return {tuple(sorted(rows[str(i)][key])) if key == "group" else rows[str(i)][key] for i in ids}
        if values(train) & values(val):
            raise ValueError(f"Training and validation share {key}")


def verify_previous(folder, spec, split, validation):
    old = checked_metadata(folder, spec, "split.json")
    for fold in ("train", "validation"):
        if not set(old[fold]).issubset(split[fold]):
            raise ValueError(f"Changed {fold} assignments")
        for key in map(str, old[fold]):
            if old["image_provenance"][key]["image_sha256"] != split["image_provenance"][key]["image_sha256"]:
                raise ValueError(f"Changed previous photo {key}")
    ids = set(old["validation"])

    def boxes(doc):
        return sorted((a["image_id"], a["category_id"], *[round(v, 4) for v in a["bbox"]])
                      for a in doc["annotations"] if a["image_id"] in ids)

    if boxes(checked_metadata(folder, spec, "validation.json")) != boxes(validation):
        raise ValueError("Changed previous validation labels")


def load_dataset(root, name, *, training=False):
    folder, spec = dataset_dir(root, name), DATASETS[name]
    classes = checked_metadata(folder, spec, "class_map.json")
    split = checked_metadata(folder, spec, "split.json")
    reference = checked_metadata(folder, spec, "validation.json")
    check_splits(split, spec)
    if len(classes) != len(set(classes)) or len(classes) != spec["classes"]:
        raise ValueError("Unexpected class map")
    if {a["id"] for a in reference["categories"]} != set(classes):
        raise ValueError("COCO categories differ from the class map")
    if {a["id"] for a in reference["images"]} != set(split["validation"]):
        raise ValueError("COCO validation image IDs do not match")
    if training and spec["previous"]:
        previous = spec["previous"]
        verify_previous(dataset_dir(root, previous), DATASETS[previous], split, reference)
    for fold in (("train", "val") if training else ("val",)):
        ids = split["train" if fold == "train" else "validation"]
        for kind, ext, field in (("images", ".png", "image_sha256"), ("labels", ".txt", "label_sha256")):
            directory = folder / kind / fold
            if {p.name for p in directory.iterdir()} != {f"{i}{ext}" for i in ids}:
                raise ValueError(f"Missing or extra files in {directory}")
            for i in ids:
                row = split["image_provenance"][str(i)]
                path = directory / f"{i}{ext}"
                if row["split"] != fold or digest(path) != row[field]:
                    raise ValueError(f"Changed input: {path}")
    return folder, classes, reference


def create_dataset_yaml(folder, classes, output):
    path = output / "dataset.yaml"
    path.write_text(yaml.safe_dump(dict(path=str(folder.resolve()), train="images/train",
                                        val="images/val", names=list(map(str, classes)))))
    return path
