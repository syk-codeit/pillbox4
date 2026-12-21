"""Faster R-CNN baseline on one reviewed split, selected by internal COCO mAP."""

import csv
import math
import random
import time
from collections import Counter

import numpy as np
import torch
import yaml

from ..common.runtime import benchmark, finish_run, revision, start_run
from ..dataset import digest, load_dataset, write_json
from ..metrics import validate_model
from ..predictor import load_model
from .data import loader
from .model import initialize, save


def lr_factor(step, warmup, total):
    if step < warmup:
        return 0.001 + 0.999 * step / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def run_epoch(model, stream, device, cfg, optimizer, scheduler, scaler):
    model.train()
    model.transform.min_size = tuple(cfg["augmentation"]["min_sizes"])
    opts = cfg["training"]
    totals = Counter()
    updates = 0
    for images, targets in stream:
        inputs = [image.to(device, non_blocking=True) for image in images]
        labels = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=opts["amp"]):
            losses = model(inputs, labels)
            total = sum(losses.values())
        if not torch.isfinite(total):
            raise RuntimeError(f"Nonfinite training loss: {losses}")
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), opts["max_norm"])
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= before:
            updates += 1
            scheduler.step()
        totals.update({k: v.item() for k, v in losses.items()})
        totals["total"] += total.item()
    if not updates:
        raise RuntimeError("No optimizer updates")
    return dict(optimizer_updates=updates, lr=optimizer.param_groups[0]["lr"],
                amp_scale=scaler.get_scale(), **{k: v / len(stream) for k, v in totals.items()})


def train(args, cfg, output):
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    device = torch.device(f"cuda:{args.device}" if str(args.device).isdigit() else args.device)
    torch.cuda.set_device(device)
    opts = dict(cfg["training"], device=args.device, epochs=args.epochs)
    cfg = dict(cfg, training=opts, dataset=args.dataset)
    if opts["optimizer"] != "SGD":
        raise ValueError("Expected SGD")
    random.seed(opts["seed"])
    np.random.seed(opts["seed"])
    torch.manual_seed(opts["seed"])
    folder, classes, reference = load_dataset(args.data_root, args.dataset, training=True)
    model = initialize(args.data_root, len(classes), cfg).to(device)
    stream = loader(folder, len(classes), cfg)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                                lr=opts["lr"], momentum=opts["momentum"], weight_decay=opts["weight_decay"])
    steps = len(stream) * args.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, opts["warmup_iters"], steps))
    scaler = torch.amp.GradScaler("cuda", enabled=opts["amp"])
    write_json(output / "class_map.json", classes)
    (output / "config.yaml").write_text(yaml.safe_dump(cfg))
    write_json(output / "environment.json", dict(
        revision=revision(), torch=str(torch.__version__), cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device), planned_steps=steps,
        split_sha256=digest(folder / "split.json"), validation_sha256=digest(folder / "validation.json")))

    history = []
    updates = 0
    best = 0
    started = start_run(device)
    with (output / "results.csv").open("w", newline="") as handle:
        for epoch in range(1, args.epochs + 1):
            tick = time.perf_counter()
            row = run_epoch(model, stream, device, cfg, optimizer, scheduler, scaler)
            updates += row["optimizer_updates"]
            metrics, _ = validate_model(model, classes, folder, reference, cfg, args.device)
            value = metrics["map"]
            if not history or value > history[best - 1]:
                save(output / "best.pt", model, classes, cfg, epoch)
                best = epoch
            history.append(value)
            write_json(output / "epoch-validation.json", history)
            record = dict(epoch=epoch, **row, internal_map75_95=value, seconds=time.perf_counter()-tick)
            if epoch == 1:
                writer = csv.DictWriter(handle, fieldnames=list(record))
                writer.writeheader()
            writer.writerow(record)
            handle.flush()
            print(f"Epoch {epoch}/{args.epochs} loss={row['total']:.5f} "
                  f"updates={row['optimizer_updates']} mAP@0.75:0.95={value:.8f}", flush=True)

    finish_run(output, device, started, updates, model)
    save(output / "final.pt", model, classes, cfg, args.epochs)
    del model, optimizer, scheduler
    torch.cuda.empty_cache()
    report = {}
    for role, epoch in (("final", args.epochs), ("best", best)):
        path = output / f"{role}.pt"
        detector, ids = load_model(path, classes, model_name="fasterrcnn")
        metrics, rows = validate_model(detector, ids, folder, reference, cfg, args.device)
        if abs(metrics["map"] - history[epoch - 1]) > 1e-6:
            raise RuntimeError(f"Failed to reproduce saved {role} score")
        report[role] = dict(metrics, epoch=epoch, sha256=digest(path))
        if role == "best":
            write_json(output / "predictions.json", rows)
            comparison = dict(cfg, inference=dict(cfg["inference"], conf=cfg["evaluation"]["comparison_conf"]))
            secondary, _ = validate_model(detector, ids, folder, reference, comparison, args.device)
            report["best_at_005"] = dict(secondary, epoch=epoch, conf=comparison["inference"]["conf"])
            benchmark(detector, ids, folder, cfg, args.device, output)
        del detector
    write_json(output / "metrics.json", report)
    print(f"Best epoch {best} / mAP@0.75:0.95 = {history[best-1]:.8f}")
