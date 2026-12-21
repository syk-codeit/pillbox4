"""Approve CVAT changes and publish the revised PillBox4 YOLO dataset."""

from collections import Counter, defaultdict
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import urlencode

from review_reference import combination_key, expected_classes


class ReviewError(Exception):
    pass


class StaleReview(ReviewError):
    pass


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def signature(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_directory(staging, destination):
    """Publish a new directory or atomically swap out an existing directory on Linux."""
    if not destination.exists():
        staging.rename(destination)
        return
    if not destination.is_dir() or destination.is_symlink():
        raise ReviewError("출력 경로가 일반 폴더가 아닙니다.")
    libc = ctypes.CDLL(None, use_errno=True)
    exchange = libc.renameat2
    exchange.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    exchange.restype = ctypes.c_int
    if exchange(-100, os.fsencode(staging), -100, os.fsencode(destination), 2):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


class DatasetBuild:
    def __init__(self, root, manifest, baseline="yolo"):
        self.root = root
        self.baseline = root / baseline
        self.revised = root / (baseline + "-revised")
        self.review = self.revised / "review"
        self.review_path = self.review / "label-revision.json"
        self.dataset_path = self.review / "dataset-revision.json"
        self.history = root / "label-revisions"
        self.history.mkdir(exist_ok=True)
        self.images = {str(item["id"]): item for item in manifest["images"]}
        self.names = {int(key): value for key, value in manifest["categories"].items()}
        self.class_map = read_json(self.baseline / "class_map.json")
        self.indices = {category: index for index, category in enumerate(self.class_map)}
        self.split = read_json(self.baseline / "split.json")
        self.fingerprint = signature([self.split, self.class_map])
        self.splits = {
            filename: folder
            for split, folder in (("train", "train"), ("validation", "val"))
            for filename in self.split[split]
        }
        groups = defaultdict(set)
        for filename, split in self.splits.items():
            groups[combination_key(expected_classes(filename))].add(split)
        self.targets = {}
        self.existing = set()
        provenance = self.split.get("image_provenance")
        for image_id, image in self.images.items():
            filename = image["file_name"]
            if filename in self.splits:
                subset = self.splits[filename]
                if provenance is not None:
                    origin = provenance.get(image_id)
                    expected = {"source": "kaggle", "file_name": filename, "split": subset}
                    if not origin or any(origin.get(key) != value for key, value in expected.items()):
                        raise ReviewError(f"{image_id}번: 기준 데이터의 이미지 출처와 분할이 일치하지 않습니다.")
                self.targets[image_id] = subset
                self.existing.add(image_id)
                continue
            excluded = self.split["excluded"].get(image_id)
            destination = groups[combination_key(expected_classes(filename))]
            if not excluded or excluded["file"] != filename or len(destination) != 1:
                raise ReviewError(f"{image_id}번: 복원할 이미지의 분할을 확인할 수 없습니다.")
            self.targets[image_id] = next(iter(destination))

    def publication(self):
        return read_json(self.dataset_path) if self.dataset_path.exists() else None

    def planned_counts(self, approved):
        restored = Counter(self.targets[key] for key in approved if key not in self.existing)
        return {
            "train": len(self.split["train"]) + restored["train"],
            "validation": len(self.split["validation"]) + restored["val"],
            "restored": sum(restored.values()),
        }

    def validate(self, image_id, observation):
        if observation.get("error"):
            raise ReviewError("{}번: {}".format(image_id, observation["error"]))
        boxes = observation["boxes"]
        image = self.images[image_id]
        used_geometry = set()
        categories = []
        for category, x1, y1, x2, y2 in boxes:
            points = (x1, y1, x2, y2)
            if not all(math.isfinite(point) for point in points) or not (
                0 <= x1 < x2 <= image["width"] and 0 <= y1 < y2 <= image["height"]
            ):
                raise ReviewError("{}번: 이미지 경계를 벗어나거나 크기가 잘못된 박스가 있습니다.".format(image_id))
            if points in used_geometry:
                raise ReviewError("{}번: 동일한 위치에 박스가 겹쳐 있습니다.".format(image_id))
            used_geometry.add(points)
            categories.append(category)
        if Counter(categories) != expected_classes(image["file_name"]):
            raise ReviewError("{}번: 파일명에 기록된 약제 조합과 박스 또는 클래스가 일치하지 않습니다.".format(image_id))
        if set(categories) - self.indices.keys():
            raise ReviewError(f"{image_id}번: 기준 YOLO 클래스에 없는 약제가 있습니다.")

    def archive(self, source, revision_id):
        with TemporaryDirectory(dir=self.history) as temporary:
            target = Path(temporary) / "revision.json"
            shutil.copyfile(source, target)
            target.replace(self.history / (revision_id + ".json"))

    def finalize(self, approvals, held_images, *, keep_review=False):
        with TemporaryDirectory(prefix=f".{self.revised.name}-", dir=self.root) as temporary:
            staged = Path(temporary)
            split, validation = self.stage_dataset(staged, approvals["images"])
            self.verify_dataset(staged, split, validation)
            write_json(staged / "split.json", split)
            write_json(staged / "validation.json", validation)
            review = staged / self.review.name
            review.mkdir()
            if keep_review:
                review_path = review / self.review_path.name
                write_json(review_path, approvals)
                self.archive(review_path, approvals["id"])
            version = {
                "id": approvals["id"],
                "baseline": self.fingerprint,
                "created_at": timestamp(),
                "train": len(split["train"]),
                "validation": len(split["validation"]),
                "held_images": held_images,
                "images": {key: signature(item["boxes"]) for key, item in approvals["images"].items()},
            }
            write_json(review / self.dataset_path.name, version)
            self.archive(review / self.dataset_path.name, "dataset-" + signature(version))
            atomic_directory(staged, self.revised)

    def stage_dataset(self, staged, approved):
        split = dict(self.split, train=list(self.split["train"]), validation=list(self.split["validation"]),
                     excluded=dict(self.split["excluded"]))
        if "image_provenance" in split:
            split["image_provenance"] = dict(split["image_provenance"])
        validation = read_json(self.baseline / "validation.json")
        shutil.copyfile(self.baseline / "class_map.json", staged / "class_map.json")
        shutil.copytree(self.baseline / "labels", staged / "labels")
        for subset in ("train", "val"):
            images = staged / "images" / subset
            images.mkdir(parents=True)
            for source in (self.baseline / "images" / subset).glob("*.png"):
                (images / source.name).symlink_to(os.path.relpath(source, images))

        sources = list((self.root / "kaggle").glob("*/train_images"))
        for image_id, decision in sorted(approved.items()):
            image = self.images[image_id]
            if image["file_name"] != decision["file_name"]:
                raise ReviewError(f"{image_id}번: 승인 기록과 원본 이미지의 파일명이 다릅니다.")
            self.validate(image_id, decision)
            subset = self.targets[image_id]
            if image_id not in self.existing:
                if len(sources) != 1 or not (sources[0] / image["file_name"]).is_file():
                    raise ReviewError(f"{image_id}번: 복원할 Kaggle 원본을 찾을 수 없습니다.")
                destination = staged / "images" / subset / (image_id + ".png")
                destination.symlink_to(os.path.relpath(sources[0] / image["file_name"], destination.parent))
                split["train" if subset == "train" else "validation"].append(image["file_name"])
                del split["excluded"][image_id]
                if "image_provenance" in split:
                    split["image_provenance"][image_id] = {
                        "source": "kaggle", "split": subset, "file_name": image["file_name"],
                    }
                if subset == "val":
                    validation["images"].append({
                        "id": int(image_id),
                        "file_name": image_id + ".png",
                        "width": image["width"],
                        "height": image["height"],
                    })
            labels = staged / "labels" / subset / (image_id + ".txt")
            self.write_labels(labels, image, decision["boxes"])

        validation_ids = {int(key) for key in approved if self.targets[key] == "val"}
        validation["annotations"] = [
            record for record in validation["annotations"] if record["image_id"] not in validation_ids
        ]
        next_id = max((box["id"] for box in validation["annotations"]), default=0) + 1
        for image_id in sorted(validation_ids):
            for category, x1, y1, x2, y2 in approved[str(image_id)]["boxes"]:
                width, height = x2 - x1, y2 - y1
                validation["annotations"].append({
                    "id": next_id, "image_id": image_id, "category_id": category,
                    "bbox": [x1, y1, width, height], "area": width * height, "iscrowd": 0,
                })
                next_id += 1
        validation["images"].sort(key=lambda image: image["id"])
        split["train"].sort()
        split["validation"].sort()
        if "category_counts" in split:
            split["category_counts"] = {}
            for subset, key in (("train", "train"), ("val", "validation")):
                counts = Counter()
                for filename in split[key]:
                    counts.update(expected_classes(filename))
                split["category_counts"][subset] = {str(category): count for category, count in sorted(counts.items())}
        return split, validation

    def write_labels(self, path, image, boxes):
        lines = []
        for category, x1, y1, x2, y2 in boxes:
            values = (
                (x1 + x2) / (2 * image["width"]), (y1 + y2) / (2 * image["height"]),
                (x2 - x1) / image["width"], (y2 - y1) / image["height"],
            )
            lines.append(f"{self.indices[category]} " + " ".join(f"{value:.10f}" for value in values))
        path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")

    def verify_dataset(self, staged, split, validation):
        image_ids = {}
        groups = {}
        for subset, key in (("train", "train"), ("val", "validation")):
            images = {path.stem for path in (staged / "images" / subset).glob("*.png") if path.is_file()}
            labels = {path.stem for path in (staged / "labels" / subset).glob("*.txt") if path.is_file()}
            if images != labels or len(images) != len(split[key]):
                raise ReviewError(f"{subset}: 이미지, 라벨 및 분할 목록이 일치하지 않습니다.")
            image_ids[subset] = {int(key) for key in images}
            groups[subset] = {combination_key(expected_classes(name)) for name in split[key]}

        if "image_provenance" in split:
            for subset, key in (("train", "train"), ("val", "validation")):
                sources = {int(image_id): origin for image_id, origin in split["image_provenance"].items()
                           if origin["split"] == subset}
                filenames = Counter(Path(filename).name for filename in split[key])
                if sources.keys() != image_ids[subset] or Counter(o["file_name"] for o in sources.values()) != filenames:
                    raise ReviewError(f"{subset}: 이미지 출처가 분할 목록과 일치하지 않습니다.")
        if image_ids["train"] & image_ids["val"] or groups["train"] & groups["val"]:
            raise ReviewError("학습 및 검증에 동일 이미지 또는 약제 조합이 있습니다.")
        if ({image["id"] for image in validation["images"]} != image_ids["val"] or
                {box["image_id"] for box in validation["annotations"]} != image_ids["val"]):
            raise ReviewError("검증 분할과 COCO 검증 라벨의 이미지 목록이 일치하지 않습니다.")


class Dataset(DatasetBuild):
    @contextmanager
    def lock(self, shared=False):
        with (self.root / ".label-review.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
            yield

    def approvals(self):
        path = self.review_path
        if not path.exists():
            path = self.revised / "label-revision.json"
        value = read_json(path) if path.exists() else {"id": None, "images": {}}
        if value["id"] and not self.compatible(value):
            raise ReviewError("기준 데이터의 분할 또는 클래스 매핑이 달라졌습니다.")
        return value

    def compatible(self, value):
        return value["baseline"] == self.fingerprint

    def confirmed_approvals(self, publication):
        path = self.history / (publication["id"] + ".json")
        if not path.is_file():
            raise ReviewError("수정본을 확정할 때 사용한 검수 기록을 찾을 수 없습니다.")
        approvals = read_json(path)
        record = {key: value for key, value in approvals.items() if key != "id"}
        hashes = {key: signature(item["boxes"]) for key, item in approvals["images"].items()}
        if (approvals["id"] != publication["id"] or signature(record) != publication["id"]
                or hashes != publication["images"] or not self.compatible(approvals)):
            raise ReviewError("수정본과 확정 검수 기록이 일치하지 않습니다.")
        return approvals

    def holds(self):
        path = self.history / "holds.json"
        return read_json(path) if path.exists() else {}

    def saved(self, request, job_id, task_id):
        frames = request("/jobs/{}/data/meta".format(job_id))["frames"]
        results = request("/labels?" + urlencode({"task_id": task_id, "page_size": 100}))["results"]
        labels = {}
        for label in results:
            number, separator, remainder = label["name"].partition(" | ")
            if separator and number.isdigit() and int(number) in self.names:
                labels[label["id"]] = int(number)
        payload = request("/jobs/{}/annotations".format(job_id))
        if {item["name"] for item in frames} != {item["upload_name"] for item in self.images.values()}:
            raise ReviewError("CVAT 이미지 목록이 작업 원본과 일치하지 않습니다.")
        boxes = defaultdict(list)
        errors = {}
        for shape in payload["shapes"]:
            if shape["type"] != "rectangle" or shape["label_id"] not in labels or shape.get("rotation", 0):
                errors[shape["frame"]] = "약제 클래스가 지정된 회전 없는 사각형만 반영할 수 있습니다."
                continue
            boxes[shape["frame"]].append([labels[shape["label_id"]], *shape["points"]])
        for track in payload["tracks"]:
            for shape in track["shapes"]:
                errors[shape["frame"]] = "동영상 트랙 라벨은 반영할 수 있습니다."
        metadata = {frame["name"]: (number, frame) for number, frame in enumerate(frames)}
        saved = {}
        for image_id, image in self.images.items():
            number, frame = metadata[image["upload_name"]]
            if (frame["width"], frame["height"]) != (image["width"], image["height"]):
                raise ReviewError("CVAT 이미지 크기가 작업 원본과 일치하지 않습니다.")
            saved[image_id] = {"frame": number, "boxes": sorted(boxes[number]), "error": errors.get(number)}
        return saved

    def baseline_boxes(self, image_id, *, include_out_of_bounds=False):
        image = self.images[image_id]
        annotations = image["boxes"]
        if include_out_of_bounds:
            annotations = annotations + image.get("out_of_bounds", [])
        boxes = []
        for box in annotations:
            x, y, width, height = box["bbox"]
            boxes.append([box["category_id"], x, y, x + width, y + height])
        return sorted(boxes)

    def status(self, saved):
        approvals = self.approvals()
        holds = self.holds()
        published = self.publication()
        included = published["images"] if published else {}
        rows = []
        for image_id, image in self.images.items():
            approved = approvals["images"].get(image_id)
            before = approved["boxes"] if approved else self.baseline_boxes(image_id)
            observation = saved[image_id]
            after = observation["boxes"]
            changed = before != after or bool(observation.get("error"))
            held = changed and holds.get(image_id) == signature(observation)
            apply_error = None
            if changed:
                try:
                    self.validate(image_id, observation)
                except ReviewError as error:
                    apply_error = str(error)
            rows.append({
                "id": image_id,
                "frame": observation["frame"],
                "issue": image["issue"],
                "width": image["width"],
                "height": image["height"],
                "split": self.targets[image_id],
                "restore": image_id not in self.existing,
                "original": self.baseline_boxes(image_id, include_out_of_bounds=True),
                "before": before,
                "after": after,
                "changed": changed,
                "held": held,
                "approved": approved is not None,
                "published": approved is not None and included.get(image_id) == signature(approved["boxes"]),
                "error": observation.get("error"),
                "apply_error": apply_error,
            })
        return {
            "revision": signature([saved, approvals["id"], holds, published]),
            "rows": rows,
            "approved_count": len(approvals["images"]),
            "revised": approvals["id"],
            "dataset": published,
            "can_finalize": bool(approvals["id"] and (published is None or published["id"] != approvals["id"]) and
                                 not any(row["changed"] and not row["held"] for row in rows)),
            **self.planned_counts(approvals["images"]),
        }

    def publish(self, saved, expected_revision, ids, action):
        status = self.status(saved)
        if status["revision"] != expected_revision:
            raise StaleReview("CVAT 저장본이나 반영 상태가 달라졌습니다. 최신 변경을 다시 확인해 주세요.")
        picked = set(ids)
        changed = {row["id"] for row in status["rows"] if row["changed"]}
        if action == "finalize":
            if not status["can_finalize"]:
                raise ReviewError("데이터셋을 확정하려면 검수 대기 중인 변경을 먼저 승인하거나 보류해 주세요.")
            self.finalize(self.approvals(), [row["id"] for row in status["rows"] if row["held"]], keep_review=True)
        elif action in ("apply", "hold"):
            if not picked or not picked <= changed:
                raise ReviewError("변경된 이미지를 선택해 주세요.")
            if action == "apply":
                self.apply(saved, sorted(picked))
            else:
                self.hold(saved, sorted(picked))
        else:
            raise ReviewError("지원하지 않는 요청입니다.")
        return self.status(saved)

    def hold(self, saved, picked):
        holds = self.holds()
        holds.update({key: signature(saved[key]) for key in picked})
        with TemporaryDirectory(dir=self.history) as temporary:
            staged = Path(temporary) / "holds.json"
            write_json(staged, holds)
            staged.replace(self.history / "holds.json")

    def apply(self, saved, picked):
        previous = self.approvals()
        approved = previous["images"].copy()
        for image_id in picked:
            observation = saved[image_id]
            self.validate(image_id, observation)
            image = self.images[image_id]
            approved[image_id] = {
                "boxes": observation["boxes"],
                "split": self.targets[image_id],
                "file_name": image["file_name"],
                "approved_at": timestamp(),
            }
        version = {
            "baseline": self.fingerprint,
            "parent": previous["id"],
            "created_at": timestamp(),
            "updated_images": picked,
            "images": approved,
        }
        version["id"] = signature(version)
        self.review.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.review) as temporary:
            staged = Path(temporary) / "label-revision.json"
            write_json(staged, version)
            self.archive(staged, version["id"])
            staged.replace(self.review_path)
