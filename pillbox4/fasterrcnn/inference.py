"""Single-view FP32 inference. Torchvision restores boxes to source pixels."""

from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from ..common.detection import Detection
from ..official import image_paths


def unpack(result):
    labels = result["labels"]
    if (labels < 1).any():
        raise ValueError("Unexpected background detection")
    return torch.cat((result["boxes"], result["scores"][:, None],
                      (labels - 1).float()[:, None]), dim=1).cpu()


def read(photo):
    if isinstance(photo, Image.Image):
        return to_tensor(photo.convert("RGB"))
    with Image.open(photo) as image:
        return to_tensor(image.convert("RGB"))


@torch.inference_mode()
def detect(model, source, config, device):
    target = torch.device(f"cuda:{device}" if str(device).isdigit() else device)
    if next(model.parameters()).device != target:
        model.to(target)
    if model.training:
        model.eval()
    model.transform.min_size = (config["min_size"],)
    model.transform.max_size = config["max_size"]
    if isinstance(source, Image.Image):
        paths = [source]
    else:
        path = Path(source)
        paths = image_paths(path) if path.is_dir() else [path]
    for start in range(0, len(paths), config["batch"]):
        chunk = paths[start:start + config["batch"]]
        images = [read(path).to(target) for path in chunk]
        for path, image, result in zip(chunk, images, model(images), strict=True):
            yield Detection(str(path) if isinstance(path, Path) else "",
                            tuple(image.shape[-2:]), unpack(result))
