"""Record comparable GPU measurements separately from validation scores."""

import os
import statistics
import subprocess
import time

import torch
import torchvision
from PIL import Image

from ..dataset import ROOT, write_json
from ..official import image_paths
from ..predictor import infer, select


def revision():
    if (ROOT / "revision.txt").exists():
        return (ROOT / "revision.txt").read_text().strip()
    try:
        return subprocess.check_output(["git", "describe", "--always", "--dirty"],
                                       cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("PILLBOX_REVISION", "unknown")


def start_run(device):
    torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter()


def finish_run(output, device, started, updates, model):
    torch.cuda.synchronize(device)
    write_json(output / "runtime.json", {
        "gpu": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "seconds_through_last_validation": time.perf_counter() - started,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "optimizer_updates": updates,
        "parameters": sum(p.numel() for p in model.parameters()),
    })


def benchmark(model, classes, folder, cfg, device, output):
    """Single decoded image to selected detections, excluding disk I/O and warmup."""
    config = dict(cfg["inference"], batch=1)
    paths = image_paths(folder / "images/val")
    samples = []
    for path in paths[:5] + paths:
        with Image.open(path) as image:
            photo = image.convert("RGB")
        if str(device) != "cpu":
            torch.cuda.synchronize()
        start = time.perf_counter()
        result, = infer(model, photo, config, device, fallback=True)
        select(result.boxes.tolist(), result.orig_shape, classes, config)
        if str(device) != "cpu":
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    samples = samples[min(5, len(paths)):]
    write_json(output / "latency.json", dict(
        batch=1, images=len(samples), median_ms=statistics.median(samples),
        mean_ms=statistics.mean(samples), device=str(device),
        gpu=torch.cuda.get_device_name() if str(device) != "cpu" else None,
        parameters=sum(p.numel() for p in model.parameters())))
