"""Detection transforms. Each target row is [class, x1, y1, x2, y2] in pixels."""

import random

import cv2
import numpy as np


def mosaic(samples, size):
    image = np.full((2 * size, 2 * size, 3), 114, dtype=np.uint8)
    cy, cx = (int(random.uniform(size / 2, 1.5 * size)) for _ in range(2))
    targets = []
    for i, (photo, rows) in enumerate(samples):
        h, w = photo.shape[:2]
        x, y = (cx - w if i % 2 == 0 else cx), (cy - h if i < 2 else cy)
        l, t = max(0, x), max(0, y)
        r, b = min(x + w, 2 * size), min(y + h, 2 * size)
        image[t:b, l:r] = photo[t-y:b-y, l-x:r-x]
        rows[:, 1:] += (x, y, x, y)
        targets.append(rows)
    rows = np.concatenate(targets)
    rows[:, 1:] = rows[:, 1:].clip(0, 2 * size)
    return image, rows[(rows[:, 3:5] > rows[:, 1:3]).all(1)]


def augment(image, rows, size, cfg):
    scale = random.uniform(1 - cfg["scale"], 1 + cfg["scale"])
    shift = cfg["translate"]
    dx, dy = (size * random.uniform(0.5 - shift, 0.5 + shift) - d * scale / 2
              for d in (image.shape[1], image.shape[0]))
    matrix = np.array([[scale, 0, dx], [0, scale, dy]])
    image = cv2.warpAffine(image, matrix, (size, size), borderValue=(114, 114, 114))
    original = (rows[:, 3:5] - rows[:, 1:3]) * scale
    rows[:, 1:] = (rows[:, 1:] * scale + (dx, dy, dx, dy)).clip(0, size)
    w, h = (rows[:, 3:5] - rows[:, 1:3]).T
    ratio = np.maximum(w, h) / (np.minimum(w, h) + 1e-16)
    rows = rows[(w > 2) & (h > 2) & (w * h > 0.1 * original.prod(1)) & (ratio < 100)]

    hue, sat, val = np.random.uniform(-1, 1, 3) * [cfg["hsv_h"], cfg["hsv_s"], cfg["hsv_v"]]
    levels = np.arange(256)
    lut = np.stack(((levels + hue * 180) % 180, (levels * (1 + sat)).clip(0, 255),
                    (levels * (1 + val)).clip(0, 255)), 1).astype(np.uint8)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    image = cv2.cvtColor(cv2.LUT(hsv, lut[None]), cv2.COLOR_HSV2BGR)
    if random.random() < cfg["fliplr"]:
        image = image[:, ::-1]
        rows[:, [1, 3]] = size - rows[:, [3, 1]]
    return image, rows
