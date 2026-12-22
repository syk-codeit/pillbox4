from collections import deque
from math import ceil
import random

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .augmentations import augment, mosaic


class Pills(Dataset):
    def __init__(self, folder, fold, cfg, nc):
        self.paths = sorted((folder / "images" / fold).glob("*.png"))
        self.labels = []
        self.training = fold == "train"
        self.size = cfg["training"]["imgsz"]
        self.aug = cfg["augmentation"]
        self.use_mosaic = self.training
        self.recent = deque(maxlen=min(len(self.paths), 8 * cfg["training"]["batch"], 1000))
        for path in self.paths:
            source = folder / "labels" / fold / (path.stem + ".txt")
            rows = np.loadtxt(source, dtype=np.float32, ndmin=2)
            if (rows.shape[1] != 5 or not np.isfinite(rows).all()
                    or (rows[:, 0] != rows[:, 0].astype(int)).any()
                    or (rows[:, 0] < 0).any() or (rows[:, 0] >= nc).any()
                    or (rows[:, 3:] <= 0).any() or (rows[:, 1:] < 0).any() or (rows[:, 1:] > 1).any()):
                raise ValueError(f"Invalid YOLO label: {source}")
            self.labels.append(rows)

    def __len__(self):
        return len(self.paths)

    def read(self, index):
        image = cv2.imread(str(self.paths[index]))
        if image is None:
            raise ValueError(f"Cannot read {self.paths[index]}")
        h, w = image.shape[:2]
        scale = self.size / max(h, w)
        w, h = (min(self.size, ceil(d * scale)) for d in (w, h))
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        rows = self.labels[index].copy()
        center, radius = rows[:, 1:3] * (w, h), rows[:, 3:] * (w / 2, h / 2)
        rows[:, 1:3], rows[:, 3:] = center - radius, center + radius
        return image, rows

    def __getitem__(self, index):
        image, rows = self.read(index)
        self.recent.append(index)
        if self.use_mosaic and random.random() < self.aug["mosaic"]:
            extras = [self.read(j) for j in random.choices(list(self.recent), k=3)]
            image, rows = mosaic([(image, rows), *extras], self.size)
        else:
            dh, dw = self.size - image.shape[0], self.size - image.shape[1]
            left, top = dw // 2, dh // 2
            image = cv2.copyMakeBorder(image, top, dh - top, left, dw - left,
                                        cv2.BORDER_CONSTANT, value=(114, 114, 114))
            rows[:, 1:] += (left, top, left, top)
        if self.training:
            image, rows = augment(image, rows, self.size, self.aug)
        rgb = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
        return torch.from_numpy(rgb), torch.from_numpy(rows)


def collate(samples):
    images, labels = zip(*samples)
    padded = torch.zeros(len(labels), max(1, max(map(len, labels))), 5)
    for i, boxes in enumerate(labels):
        padded[i, :len(boxes)] = boxes
    return torch.stack(images), padded


def loader(folder, fold, cfg, nc):
    opts = cfg["training"]
    dataset = Pills(folder, fold, cfg, nc)
    return DataLoader(dataset, batch_size=opts["batch"] * (1 if dataset.training else 2),
                      shuffle=dataset.training, num_workers=opts["workers"], pin_memory=True,
                      generator=torch.Generator().manual_seed(6148914691236517205 + opts["seed"]),
                      collate_fn=collate)
