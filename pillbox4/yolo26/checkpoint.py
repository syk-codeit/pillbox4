"""Versioned tensor-only checkpoints with ordered category IDs."""

from pathlib import Path

import torch

from .models.head import CLASS_WIDTH
from .models.yolo26n import YOLO26n

FORMAT = "pillbox4.yolo26n.v1"


def checkpoint(model, class_ids, **metadata):
    return dict(format=FORMAT, nc=model.nc, class_width=CLASS_WIDTH,
                class_ids=list(class_ids), state_dict=dict(model.state_dict()), **metadata)


def read_checkpoint(path):
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    nc, ids = data["nc"], data["class_ids"]
    if (data["format"] != FORMAT or data["class_width"] != CLASS_WIDTH
            or nc not in (56, 80, 118) or len(ids) != nc or len(set(ids)) != nc
            or not all(type(i) is int for i in ids)):
        raise ValueError("Invalid YOLO26n checkpoint or category order")
    return data


def restore(path):
    data = read_checkpoint(path)
    model = YOLO26n(data["nc"])
    model.load_state_dict(data["state_dict"], strict=True)
    return model, data["class_ids"]


def initialize(path, nc):
    """Transfer all pretrained tensors except the two branches' class projections."""
    data = read_checkpoint(path)
    if data["nc"] != 80 or nc not in (56, 118):
        raise ValueError("Expected COCO initialization and 56 or 118 target classes")
    model = YOLO26n(nc)
    state = data["state_dict"]
    target = model.state_dict()
    excluded = {f"model.23.{branch}.{i}.2.{parameter}"
                for branch in ("cv3", "one2one_cv3") for i in range(3)
                for parameter in ("weight", "bias")}
    if state.keys() != target.keys() or {k for k in state if state[k].shape != target[k].shape} != excluded:
        raise ValueError("Unexpected pretrained architecture")
    model.load_state_dict({k: target[k] if k in excluded else v for k, v in state.items()}, strict=True)
    return model
