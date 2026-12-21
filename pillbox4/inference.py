"""Batched FP32 inference using the one-to-many branch and per-class NMS."""

import platform
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms

from .official import image_paths


@dataclass
class Detection:
    path: str
    orig_shape: tuple[int, int]
    boxes: torch.Tensor


def letterbox(image, size, rectangular):
    h, w = image.shape[:2]
    gain = size / max(h, w)
    rh, rw = max(round(h * gain), 1), max(round(w * gain), 1)
    dh, dw = size - rh, size - rw
    if rectangular:
        dh, dw = dh % 32, dw % 32
    if (h, w) != (rh, rw):
        image = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
    top, left = dh // 2, dw // 2
    padded = cv2.copyMakeBorder(image, top, dh - top, left, dw - left,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, (left, top, rw / w, rh / h)


def filter_boxes(pred, threshold, iou, limit, shape, transform):
    values = pred.T[pred[4:].amax(0) > threshold]
    conf, labels = values[:, 4:].max(1)
    center, half = values[:, :2], values[:, 2:4] / 2
    boxes = torch.cat((center - half, center + half), 1)
    keep = nms(boxes + labels[:, None].float() * 7680, conf, iou)[:limit]
    boxes = boxes[keep]
    left, top, sx, sy = transform
    boxes[:, 0::2].sub_(left).div_(sx).clamp_(0, shape[1])
    boxes[:, 1::2].sub_(top).div_(sy).clamp_(0, shape[0])
    return torch.cat((boxes, conf[keep, None], labels[keep, None].float()), 1).cpu()


def batches(source, size):
    if isinstance(source, Image.Image):
        yield [("", np.asarray(source.convert("RGB")))]
        return
    path = Path(source)
    paths = image_paths(path) if path.is_dir() else [path]
    for i in range(0, len(paths), size):
        batch = []
        for filename in paths[i:i + size]:
            image = cv2.imread(str(filename), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Unreadable photo: {filename}")
            batch.append((str(filename), cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        yield batch


@torch.inference_mode()
def detect(model, source, config, device, threshold):
    target = torch.device(f"cuda:{device}" if str(device).isdigit() else device)
    use_nhwc = (target.type == "cpu" and platform.machine() in ("AMD64", "x86_64")
                and torch.backends.mkldnn.is_available() and torch.backends.mkldnn.enabled)
    model.to(target, memory_format=torch.channels_last if use_nhwc else torch.contiguous_format).eval()
    for batch in batches(source, config["batch"]):
        rectangular = len({photo.shape for _, photo in batch}) == 1
        inputs, transforms = zip(*(letterbox(photo, config["imgsz"], rectangular) for _, photo in batch))
        tensor = torch.from_numpy(np.stack(inputs)).permute(0, 3, 1, 2).contiguous()
        predictions = model(tensor.to(target).float().div_(255))
        for (path, photo), pred, transform in zip(batch, predictions, transforms, strict=True):
            shape = photo.shape[:2]
            boxes = filter_boxes(pred, threshold, config["iou"], config["max_det"], shape, transform)
            yield Detection(path, shape, boxes)
