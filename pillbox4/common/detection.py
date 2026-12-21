from dataclasses import dataclass

import torch


@dataclass
class Detection:
    path: str
    orig_shape: tuple[int, int]
    boxes: torch.Tensor
