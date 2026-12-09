"""Stage one LUDO queue job from Siyooni's local PillBox4 data."""

import argparse
from contextlib import nullcontext
import fcntl
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

MODEL = Path(__file__).resolve().parents[1]
ROOT = MODEL.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from dataset import digest, layout, test_records, write_json

INITIAL_WEIGHT_SHA256 = {
    "yolo26n": "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
    "yolo26s": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
    "yolo26m": "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7",
    "yolo26x": "9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92",
}
DEFAULT_IMAGE = "pillbox4-yolo26:torch210-cu128-5e726e9-r1"


def link_or_copy(source, destination):
    source = Path(source).resolve(strict=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)
    return destination


def select_weights(args):
    if args.action == "infer":
        trained = args.run_dir / "train" / "result"
        weight = trained / "selected.pt"
        metrics = json.loads((trained / "validation_metrics.json").read_text())
        if metrics.get("model", "yolo26m") != args.model:
            raise ValueError(f"Checkpoint belongs to {metrics.get('model', 'yolo26m')}, requested {args.model}")
        if metrics["smoke"] or digest(weight) != metrics["checkpoint_sha256"]:
            raise ValueError("Inference requires the verified full-training checkpoint")
    else:
        weight = args.data_root / "weights" / f"{args.model}.pt"
        if digest(weight) != INITIAL_WEIGHT_SHA256[args.model]:
            raise ValueError(f"Initial {args.model} weight checksum mismatch")
    return weight


def prepare_phase(args, phase, weight):
    source = phase / "source"
    inputs = phase / "input"
    derived = args.dataset_dir or args.data_root / "yolo"
    review = derived / "review"
    publication = review / "dataset-revision.json"
    if (review / "label-revision.json").exists() and not publication.is_file():
        raise ValueError("yolo-revised/ 데이터셋을 먼저 확정해 주세요.")
    source.mkdir(parents=True)
    inputs.mkdir()
    shutil.copyfile(args.config, source / "config.json")
    shutil.copyfile(MODEL / "scripts" / "run.py", source / "run.py")
    link_or_copy(weight, inputs / "weights.pt")
    if args.action == "infer":
        shutil.copyfile(derived / "class_map.json", inputs / "class_map.json")
        _, directory, _ = layout(args.data_root / "kaggle")
        records = test_records(directory)
        if len(records) != 842:
            raise ValueError("Expected 842 official test images")
        images = inputs / "images"
        images.mkdir()
        for image_id, record in records.items():
            link_or_copy(record.path, images / f"{image_id}.png")
    else:
        for name in ("class_map.json", "split.json", "validation.json"):
            shutil.copyfile(derived / name, inputs / name)
        for name in ("images", "labels"):
            shutil.copytree(derived / name, inputs / name, copy_function=link_or_copy)

    if publication.is_file():
        revision = json.loads(publication.read_text(encoding="utf-8"))
        approved = derived.parent / "label-revisions" / (revision["id"] + ".json")
        shutil.copyfile(approved, inputs / "label-revision.json")
        shutil.copyfile(publication, inputs / publication.name)
    else:
        for name in ("label-revision.json", "final-revision.json"):
            metadata = derived / name
            if metadata.is_file():
                shutil.copyfile(metadata, inputs / name)

    job_file = phase / "job.yaml"
    write_json(job_file, {
        "version": 1, "name": f"pillbox4-{args.model}-{args.action}", "source": "source", "input": "input",
        "image": args.image, "gpu": True, "gpu_memory_mib": args.gpu_memory_mib, "shm_size": "4g",
        "command": [
            "python", "/job/src/run.py", args.action, "--model", args.model, "--data", "/job/input",
            "--weights", "/job/input/weights.pt", "--output", "/job/output",
            "--config", "/job/src/config.json",
        ],
    })


def stage(args):
    phase = args.run_dir / args.action
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if phase.exists():
        raise ValueError(f"Job phase already exists: {phase}")
    weight = select_weights(args)
    with TemporaryDirectory(dir=args.run_dir, prefix=f".{args.action}-") as temporary:
        staged = Path(temporary) / "phase"
        derived = args.dataset_dir or args.data_root / "yolo"
        published = derived.name in {"yolo-revised", "yolo-extra-revised", "yolo-final"}
        lock_path = derived.parent / ".label-review.lock"
        with lock_path.open("a") if published else nullcontext() as lock:
            if lock is not None:
                fcntl.flock(lock, fcntl.LOCK_SH)
            prepare_phase(args, staged, weight)
        staged.rename(phase)
    print(phase / "job.yaml")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "train", "infer"))
    parser.add_argument("--model", choices=tuple(INITIAL_WEIGHT_SHA256), default="yolo26m")
    parser.add_argument("--config", type=Path, default=MODEL / "config.json")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, help="Prepared YOLO dataset (default: DATA_ROOT/yolo)")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--gpu-memory-mib", type=int, required=True)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    stage(parser.parse_args())
