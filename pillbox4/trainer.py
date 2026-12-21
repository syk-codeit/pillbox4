"""PillBox4 training with checkpoint selection on the full internal validation set."""

import csv
import math
import os
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
import ultralytics
import yaml
from ultralytics import YOLO, settings
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import strip_optimizer

from .dataset import ROOT, create_dataset_yaml, digest, load_dataset, write_json
from .metrics import evaluate


class FP32ValidationTrainer(DetectionTrainer):
    def validate(self):
        amp = self.amp
        try:
            self.amp = False
            return super().validate()
        finally:
            self.amp = amp


def revision():
    if (ROOT / "revision.txt").exists():
        return (ROOT / "revision.txt").read_text().strip()
    try:
        return subprocess.check_output(["git", "describe", "--always", "--dirty"],
                                       cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("PILLBOX_REVISION", "unknown")


def save_curves(output, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (output / "training/results.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle, skipinitialspace=True))
    epochs = [int(row["epoch"]) for row in rows]
    if epochs != list(range(1, len(history) + 1)):
        raise RuntimeError("Incomplete epoch history")
    for row, score in zip(rows, history):
        row["internal_map75_95"] = score
    with (output / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plots = output / "plots"
    plots.mkdir()
    for key in ("map", "box_loss", "cls_loss", "l1_loss"):
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        fields = ["internal_map75_95"] if key == "map" else [f"train/{key}", f"val/{key}"]
        for field in fields:
            values = [float(row[field]) for row in rows]
            if not all(map(math.isfinite, values)):
                raise RuntimeError(f"Nonfinite {field}")
            ax.plot(epochs, values, label=field, marker="o" if len(rows) == 1 else None)
        ax.set(xlabel="Epoch", ylabel="mAP@0.75:0.95" if key == "map" else key)
        ax.legend()
        fig.savefig(plots / f"{key}.png", dpi=150)
        plt.close(fig)


def train(args, cfg, output):
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    settings.update({"sync": False})
    folder, classes, reference = load_dataset(args.data_root, args.dataset, training=True)
    weights = args.data_root / cfg["model"]["weights"]
    if digest(weights) != cfg["model"]["sha256"]:
        raise ValueError("Unexpected YOLO26n initial weights")
    data = create_dataset_yaml(folder, classes, output)
    write_json(output / "class_map.json", classes)
    opts = {**cfg["training"], **cfg["augmentation"], "device": args.device, "epochs": args.epochs}
    history, best = [], {}

    def verify(trainer):
        actual = vars(trainer.args)
        for k, v in opts.items():
            if str(actual[k]) != str(v):
                raise ValueError(f"Unexpected {k}: {actual[k]} (requested {v})")
        if trainer.train_loader.batch_size != opts["batch"] or trainer.test_loader.batch_size != 2 * opts["batch"]:
            raise RuntimeError("Unexpected batch size")
        applied = yaml.safe_load((output / "training/args.yaml").read_text())
        with (output / "config.yaml").open("w") as handle:
            yaml.safe_dump(dict(cfg, dataset=args.dataset, training=opts, effective=applied), handle)
        write_json(output / "environment.json", dict(
            revision=revision(), torch=str(torch.__version__), cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(), ultralytics=ultralytics.__version__,
            split_sha256=digest(folder / "split.json"), validation_sha256=digest(folder / "validation.json")))

    def score(path):
        return evaluate(path, folder, reference, cfg, args.device, classes)

    def record(trainer):
        epoch = trainer.epoch + 1
        if epoch != len(history) + 1 or trainer.ema.updates < 1:
            raise RuntimeError("Incomplete training history")
        # Scoring a serialized checkpoint must not change the next epoch's RNG state.
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                metrics, _ = score(trainer.last)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
        value = metrics["map"]
        history.append(value)
        if not best or value > best["map"]:  # Keep the earliest epoch on ties.
            shutil.copyfile(trainer.last, output / "best.pt")
            best.update(epoch=epoch, map=value)
        if epoch == args.epochs:
            shutil.copyfile(trainer.last, output / "final.pt")
        write_json(output / "epoch-validation.json", history)
        print(f"Epoch {epoch}/{args.epochs} internal mAP@0.75:0.95 = {value:.8f}", flush=True)

    model = YOLO(str(weights))
    model.add_callback("on_train_start", verify)
    model.add_callback("on_model_save", record)
    model.train(trainer=FP32ValidationTrainer, data=str(data), project=str(output),
                name="training", exist_ok=True, **opts)
    del model
    torch.cuda.empty_cache()
    if len(history) != args.epochs:
        raise RuntimeError("Training ended early")
    report = {}
    for role, epoch in (("final", args.epochs), ("best", best["epoch"])):
        path = output / f"{role}.pt"
        strip_optimizer(path)
        metrics, rows = score(path)
        if abs(metrics["map"] - history[epoch - 1]) > 1e-6:
            raise RuntimeError(f"Failed to reproduce saved {role} score")
        report[role] = dict(metrics, epoch=epoch, sha256=digest(path))
        if role == "best":
            write_json(output / "predictions.json", rows)
    save_curves(output, history)
    write_json(output / "metrics.json", report)
    print(f"Best epoch {best['epoch']} / mAP@0.75:0.95 = {best['map']:.8f}")
