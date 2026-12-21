"""Prepare one YOLO26n job. Submission to LUDO is a separate operation."""

import argparse
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare import digest, prepare, read_json, save_json, stage_image

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP.parents[1] / "scripts"))
from dataset import prepared_test_records


def training_plan(config, name, epochs, validation):
    spec = config["datasets"][name]
    return dict(kind="train", name=f"{name}-n-e{epochs}", dataset=name, model="n",
                train_count=spec["train"], class_count=spec["classes"], validation=validation,
                weights_sha256=config["weights_sha256"], manifest_sha256=spec["manifest_sha256"],
                train_args=dict(config["training"], epochs=epochs), inference=config["inference"])


def inference_plan(config, name, epochs, report):
    spec = config["datasets"][name]
    if (report["dataset"], report["model"], report["epoch"], report["dataset_manifest_sha256"]) != (
            name, "n", epochs, spec["manifest_sha256"]):
        raise ValueError("Training report does not match the dataset or schedule")
    best = report["selected"]["internal"]
    selected = best["epoch"]
    filename = f"pillbox4_{spec['folder']}_yolo26n_e{epochs}_best-e{selected:03d}.csv"
    return dict(kind="infer", dataset=name, model="n", epoch=epochs, selected_epoch=selected,
                checkpoint_sha256=best["sha256"], inference=config["inference"], filename=filename)


def stage(args, config):
    if config["model"] != "yolo26n":
        raise ValueError("This experiment requires YOLO26n")
    name, epochs = args.dataset, args.epochs
    datasets = config["datasets"]
    spec = datasets[name]
    if args.action == "smoke":
        if name != "yolo-rev" or epochs != 1:
            raise ValueError("Use smoke with yolo-rev and --epochs 1")
    elif epochs not in spec["epochs"]:
        raise ValueError(f"{name} supports {spec['epochs']} epochs")

    run = args.run_dir / name / f"e{epochs}"
    phase = run / args.action
    if phase.exists():
        raise FileExistsError(phase)
    run.mkdir(parents=True, exist_ok=True)
    release = args.data_root / "datasets"
    with TemporaryDirectory(dir=run) as tmp:
        work = Path(tmp) / args.action
        inputs, source = work / "input", work / "source"
        inputs.mkdir(parents=True)
        source.mkdir()
        for script in ("prepare.py", "metrics.py", "run.py"):
            shutil.copyfile(EXP / "scripts" / script, source / script)
        weight = inputs / "weights.pt"
        if args.action == "infer":
            trained = run / "train/result"
            plan = inference_plan(config, name, epochs, read_json(trained / "report.json"))
            shutil.copyfile(trained / "best.pt", weight)
            if digest(weight) != plan["checkpoint_sha256"]:
                raise ValueError("Best checkpoint checksum mismatch")
            shutil.copyfile(run / "train/input/class_map.json", inputs / "class_map.json")
            records = prepared_test_records(args.data_root)
            (inputs / "images").mkdir()
            for image_id, record in records.items():
                stage_image(record.path, inputs / "images" / f"{image_id}.png")
        else:
            shutil.copyfile(args.data_root / "weights/yolo26n.pt", weight)
            if digest(weight) != config["weights_sha256"]:
                raise ValueError("Initial YOLO26n checkpoint checksum mismatch")
            refs = prepare(release, name, datasets, inputs)
            plan = training_plan(config, name, epochs, refs)
        save_json(source / "plan.json", plan)
        save_json(work / "job.yaml", {
            "version": 1, "name": f"pillbox4-{name}-n-e{epochs}-{args.action}",
            "source": "source", "input": "input", "image": config["image"], "gpu": True,
            "gpu_memory_mib": 12288 if args.action == "infer" else 8192, "shm_size": "4g",
            "command": ["python", "-u", "/job/src/run.py", "--data", "/job/input",
                        "--output", "/job/output", "--plan", "/job/src/plan.json"],
        })
        work.rename(phase)
    print(phase / "job.yaml")


if __name__ == "__main__":
    config = read_json(EXP / "config.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "train", "infer"))
    parser.add_argument("--dataset", choices=list(config["datasets"]), required=True)
    parser.add_argument("--epochs", type=int, choices=(1, 50, 100), default=50)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True, help="Shared directory for all eight runs")
    stage(parser.parse_args(), config)
