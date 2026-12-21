"""PillBox4 training with checkpoint selection on the full internal validation set."""

import csv
import math
import os
import random
import shutil
import subprocess

import cv2
import numpy as np
import torch
import yaml

from .checkpoint import checkpoint, initialize
from .data.dataset import loader
from .dataset import ROOT, digest, load_dataset, write_json
from .losses.detection import NAMES, detection_loss
from .metrics import evaluate
from .optimization import Optimizer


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


def run_epoch(model, stream, device, cfg, epoch, optimizer=None):
    training = optimizer is not None
    model.train(training)
    opts = cfg["training"]
    stream.dataset.use_mosaic = training and epoch < opts["epochs"] - cfg["augmentation"]["close_mosaic"]
    totals = torch.zeros(3, device=device)
    for index, (photos, targets) in enumerate(stream):
        photos = photos.to(device, non_blocking=True).float().div_(255)
        targets = targets.to(device, non_blocking=True)
        with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=training and opts["amp"]):
            pred = model(photos, raw=True)
            loss, parts = detection_loss(pred, targets, cfg["loss"], epoch, opts["epochs"])
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at epoch {epoch + 1}, batch {index}")
        if training:
            optimizer.backward(model, loss, epoch, index)
        totals += parts
    prefix = "train" if training else "val"
    return {f"{prefix}/{name}": value for name, value in zip(NAMES, (totals / len(stream)).tolist())}


def train(args, cfg, output):
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    device = torch.device(f"cuda:{args.device}" if str(args.device).isdigit() else args.device)
    torch.cuda.set_device(device)
    opts = dict(cfg["training"], device=args.device, epochs=args.epochs)
    cfg = dict(cfg, training=opts)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(opts["seed"])
    np.random.seed(opts["seed"])
    torch.manual_seed(opts["seed"])
    torch.use_deterministic_algorithms(opts["deterministic"], warn_only=True)
    torch.backends.cudnn.deterministic = opts["deterministic"]
    cv2.setNumThreads(1)

    folder, classes, reference = load_dataset(args.data_root, args.dataset, training=True)
    weights = args.data_root / cfg["model"]["weights"]
    if digest(weights) != cfg["model"]["sha256"]:
        raise ValueError("Unexpected YOLO26n initial weights")
    model = initialize(weights, len(classes)).to(device)
    training, validation = (loader(folder, fold, cfg, len(classes)) for fold in ("train", "val"))
    optimizer = Optimizer(model, opts, len(training))
    write_json(output / "class_map.json", classes)
    (output / "config.yaml").write_text(yaml.safe_dump(dict(cfg, dataset=args.dataset)))
    write_json(output / "environment.json", dict(
        revision=revision(), torch=str(torch.__version__), cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device), opencv=cv2.__version__,
        amp_initial_scale=optimizer.scaler.get_scale(),
        split_sha256=digest(folder / "split.json"), validation_sha256=digest(folder / "validation.json")))

    def score(path):
        with torch.random.fork_rng(devices=[device.index]):
            return evaluate(path, folder, reference, cfg, args.device, classes)

    history, best = [], {}
    log = output / "training"
    log.mkdir()
    last = log / "last.pt"
    with (log / "results.csv").open("w", newline="") as handle:
        for epoch in range(args.epochs):
            row = dict(epoch=epoch + 1)
            previous_updates = optimizer.updates
            row.update(run_epoch(model, training, device, cfg, epoch, optimizer))
            row["optimizer_updates"] = optimizer.updates - previous_updates
            row["amp_scale"] = optimizer.scaler.get_scale()
            if not optimizer.updates:
                raise RuntimeError("No optimizer updates")
            row.update(run_epoch(optimizer.ema, validation, device, cfg, epoch))
            if epoch == 0:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            # Score the serialized EMA in FP32 to keep selection and later evaluation identical.
            artifact = checkpoint(optimizer.ema, classes, epoch=epoch + 1, epochs=args.epochs,
                                  dataset=args.dataset, training=opts)
            artifact["state_dict"] = {key: v.half() if v.is_floating_point() else v
                                      for key, v in artifact["state_dict"].items()}
            torch.save(artifact, last)
            metrics, _ = score(last)
            value = metrics["map"]
            history.append(value)
            if not best or value > best["map"]:
                shutil.copyfile(last, output / "best.pt")
                best.update(epoch=epoch + 1, map=value)
            write_json(output / "epoch-validation.json", history)
            print(f"Epoch {epoch + 1}/{args.epochs} internal mAP@0.75:0.95 = {value:.8f}", flush=True)
    last.replace(output / "final.pt")
    del model, optimizer, artifact
    torch.cuda.empty_cache()
    report = {}
    for role, epoch in (("final", args.epochs), ("best", best["epoch"])):
        path = output / f"{role}.pt"
        metrics, rows = score(path)
        if abs(metrics["map"] - history[epoch - 1]) > 1e-6:
            raise RuntimeError(f"Failed to reproduce saved {role} score")
        report[role] = dict(metrics, epoch=epoch, sha256=digest(path))
        if role == "best":
            write_json(output / "predictions.json", rows)
    save_curves(output, history)
    write_json(output / "metrics.json", report)
    print(f"Best epoch {best['epoch']} / mAP@0.75:0.95 = {best['map']:.8f}")
