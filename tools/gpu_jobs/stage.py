"""Package a root command for remote execution. Never submits a job."""

import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pillbox4.cli import arguments, run_name
from pillbox4.dataset import DATASETS, configuration, dataset_dir, load_dataset
from pillbox4.official import image_paths, prepared_test_records


def copy_image(source, target):
    from PIL import Image

    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source.resolve(strict=True), target)
    with Image.open(target) as image:
        image.load()


def stage_inputs(action, args, inputs):
    root = args.data_root
    command = ["python", "-u", f"/job/src/{action}.py", "--device", args.device,
               "--data-root", "/job/input", "--output-dir", "/job/output", "--model", args.model]
    if action != "predict":
        training = action == "train"
        folder, _, _ = load_dataset(root, args.dataset, training=training)
        target = dataset_dir(inputs, args.dataset)
        target.mkdir(parents=True)
        spec = DATASETS[args.dataset]
        for filename in spec["sha256"]:
            shutil.copyfile(folder / filename, target / filename)
        for fold in (("train", "val") if training else ("val",)):
            for image in (folder / "images" / fold).glob("*.png"):
                copy_image(image, target / "images" / fold / image.name)
            shutil.copytree(folder / "labels" / fold, target / "labels" / fold)
        if training and spec["previous"]:
            previous = spec["previous"]
            old = dataset_dir(inputs, previous)
            old.mkdir()
            for filename in ("split.json", "validation.json"):
                shutil.copyfile(dataset_dir(root, previous) / filename, old / filename)
        command.extend(["--dataset", args.dataset])
    if action == "train":
        relative = configuration(args.model)["model"]["weights"]
        (inputs / relative).parent.mkdir(parents=True)
        shutil.copyfile(root / relative, inputs / relative)
        command.extend(["--epochs", str(args.epochs)])
    else:
        shutil.copyfile(args.weights, inputs / "model.pt")
        mapping = args.weights.with_name("class_map.json")
        if mapping.exists():
            shutil.copyfile(mapping, inputs / mapping.name)
        command.extend(["--weights", "model.pt"])
    if action == "predict":
        if args.format == "csv":
            if args.source != (root / "datasets/test/images").resolve():
                raise ValueError("CSV mode requires datasets/test/images")
            relative = Path("datasets/test/images")
            images = [record.path for record in prepared_test_records(root).values()]
        else:
            relative = Path("photos")
            images = image_paths(args.source) if args.source.is_dir() else [args.source]
        if not images or len({p.name for p in images}) != len(images):
            raise ValueError("Expected unique photo filenames")
        for image in images:
            copy_image(image, inputs / relative / image.name)
        command.extend(["--source", str(Path("/job/input") / relative), "--format", args.format])
        if args.output:
            command.extend(["--output", str(Path("/job/output") / args.output.name)])
    if action == "evaluate" and args.benchmark:
        command.append("--benchmark")
    return command


def stage(action, args):
    if args.output_dir:
        raise ValueError("Use gpu-fetch --dest to choose a result directory")
    if action == "train":
        default = f"{args.dataset}-e{args.epochs}"
    elif action == "evaluate":
        default = f"{args.dataset}-{args.weights.stem}-eval"
    else:
        default = f"{args.weights.parent.name}-predict"
    name = run_name(args, default)
    job = args.data_root / "jobs" / name
    if job.exists():
        raise FileExistsError(f"Choose another --name: {job}")
    job.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=job.parent) as tmp:
        work = Path(tmp) / "job"
        src, inputs = work / "source", work / "input"
        inputs.mkdir(parents=True)
        src.mkdir()
        shutil.copyfile(ROOT / f"{action}.py", src / f"{action}.py")
        for item in ("pillbox4", "configs"):
            shutil.copytree(ROOT / item, src / item, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if (ROOT / ".git").exists() and shutil.which("git"):
            revision = subprocess.check_output(["git", "describe", "--always", "--dirty"], cwd=ROOT, text=True)
            (src / "revision.txt").write_text(revision)
        spec = yaml.safe_load(Path(__file__).with_name("job.yaml").read_text())
        spec.update(name=f"pillbox4-{name}", command=stage_inputs(action, args, inputs))
        if args.model == "fasterrcnn" and action == "train":
            spec["gpu_memory_mib"] = 16384
        elif action != "train":
            spec["gpu_memory_mib"] = 12288
        (work / "job.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
        work.rename(job)
    print(job / "job.yaml")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "evaluate", "predict"):
        sys.exit("Usage: stage.py {train,evaluate,predict} [options]")
    stage(sys.argv[1], arguments(sys.argv[1], sys.argv[2:]))
