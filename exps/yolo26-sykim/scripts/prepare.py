"""Build a checked training input from a reviewed PillBox4 release."""

import hashlib
import json
import os
import shutil
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage_image(source, target):
    from PIL import Image

    source = source.resolve(strict=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)
    with Image.open(target) as image:
        if image.format != "PNG":
            raise ValueError(f"Expected a PNG image: {target}")
        image.load()


def check_previous(previous, split, full):
    """Preserve both assignments and the reference boxes used in paired comparisons."""
    old = read_json(previous / "split.json")
    for fold in ("train", "validation"):
        if not set(old[fold]).issubset(split[fold]):
            raise ValueError(f"Changed previous {fold} assignment")
        for key in map(str, old[fold]):
            if old["image_provenance"][key]["image_sha256"] != split["image_provenance"][key]["image_sha256"]:
                raise ValueError(f"Changed previous image: {key}")
    subset = set(old["validation"])
    reference = read_json(previous / "validation.json")

    def boxes(doc):
        return sorted((a["image_id"], a["category_id"], *[round(v, 4) for v in a["bbox"]])
                      for a in doc["annotations"] if a["image_id"] in subset)

    if {row["id"] for row in reference["images"]} != subset or boxes(reference) != boxes(full):
        raise ValueError("Previous validation labels differ from the internal validation set")
    return reference


def prepare(release, name, datasets, target):
    spec = datasets[name]
    source = release / spec["folder"]
    checksums = {}
    for filename in ("class_map.json", "split.json"):
        shutil.copyfile(source / filename, target / filename)
        checksums[filename] = digest(target / filename)
    classes = read_json(target / "class_map.json")
    split = read_json(target / "split.json")
    train, val = set(split["train"]), set(split["validation"])
    if (len(train), len(val), len(set(classes))) != (spec["train"], spec["validation"], spec["classes"]):
        raise ValueError(f"Unexpected dataset sizes: {name}")
    if train & val or len(classes) != len(set(classes)):
        raise ValueError("Overlapping splits or duplicate class IDs")

    groups, hashes = {}, {}
    for fold, ids in (("train", train), ("val", val)):
        groups[fold], hashes[fold] = set(), set()
        for kind in ("images", "labels"):
            (target / kind / fold).mkdir(parents=True)
        for image_id in sorted(ids):
            row = split["image_provenance"][str(image_id)]
            if row["split"] != fold:
                raise ValueError(f"Wrong split for {image_id}")
            groups[fold].add(tuple(sorted(row["group"])))
            hashes[fold].add(row["image_sha256"])
            image = f"images/{fold}/{image_id}.png"
            label = f"labels/{fold}/{image_id}.txt"
            stage_image(source / image, target / image)
            shutil.copyfile(source / label, target / label)
            for path, field in ((image, "image_sha256"), (label, "label_sha256")):
                checksums[path] = digest(target / path)
                if checksums[path] != row[field]:
                    raise ValueError(f"Changed input: {path}")
    if groups["train"] & groups["val"] or hashes["train"] & hashes["val"]:
        raise ValueError("A photo or pill combination occurs in both splits")

    refs = {}

    def register(key, filename, directory, doc):
        if {item["id"] for item in doc["categories"]} != set(classes):
            raise ValueError(f"Unexpected categories: {key}")
        checksums[filename] = digest(target / filename)
        refs[key] = dict(reference=filename, images=directory, count=len(doc["images"]),
                         present_classes=len({a["category_id"] for a in doc["annotations"]}),
                         sha256=checksums[filename])

    shutil.copyfile(source / "validation.json", target / "validation.json")
    full = read_json(target / "validation.json")
    if {image["id"] for image in full["images"]} != val:
        raise ValueError("Internal validation images do not match the split")
    register("internal", "validation.json", "images/val", full)
    if spec["previous"]:
        previous = release / datasets[spec["previous"]]["folder"]
        reference = check_previous(previous, split, full)
        filename, directory = "validation-previous.json", "evaluation/previous"
        if spec["classes"] != datasets[spec["previous"]]["classes"]:
            reference["categories"] = full["categories"]
            save_json(target / filename, reference)
        else:
            shutil.copyfile(previous / "validation.json", target / filename)
        (target / directory).mkdir(parents=True)
        for item in reference["images"]:
            photo = f"{item['id']}.png"
            stage_image(target / "images/val" / photo, target / directory / photo)
        register("previous", filename, directory, reference)

    save_json(target / "input-checksums.json", checksums)
    if digest(target / "input-checksums.json") != spec["manifest_sha256"]:
        raise ValueError(f"Dataset does not match the reviewed release: {name}")
    save_json(target / "refs.json", refs)
    return refs
