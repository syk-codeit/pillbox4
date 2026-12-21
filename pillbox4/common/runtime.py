"""Record comparable GPU measurements separately from validation scores."""

import os
import subprocess
import time

import torch
import torchvision

from ..dataset import ROOT, write_json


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
