"""Convert reviewed normalized annotations to pixel boxes before augmentation."""

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2 as T

from ..official import image_paths


def target_for(label_path, width, height, count):
    boxes, labels = [], []
    for line in label_path.read_text().splitlines():
        category, *coords = line.split()
        x, y, w, h = map(float, coords)
        label = int(category) + 1
        if not 1 <= label <= count or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"Invalid training label: {label_path}")
        boxes.append([max(0, x-w/2)*width, max(0, y-h/2)*height,
                      min(1, x+w/2)*width, min(1, y+h/2)*height])
        labels.append(label)
    return dict(boxes=tv_tensors.BoundingBoxes(
        torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        format="XYXY", canvas_size=(height, width)), labels=torch.tensor(labels, dtype=torch.long))


class PillDataset(Dataset):
    def __init__(self, folder, count, aug):
        self.images = image_paths(folder / "images/train")
        self.labels = folder / "labels/train"
        self.count = count
        self.transform = T.Compose([
            T.ToImage(),
            T.RandomApply([T.RandomHorizontalFlip(1.), T.RandomVerticalFlip(1.)], p=aug["rotate180"]),
            T.ColorJitter(brightness=aug["brightness"], contrast=aug["contrast"],
                          saturation=aug["saturation"]),
            T.ToDtype(torch.float32, scale=True),
            T.SanitizeBoundingBoxes(),
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        path = self.images[idx]
        with Image.open(path) as photo:
            image = photo.convert("RGB")
        target = target_for(self.labels / f"{path.stem}.txt", *image.size, self.count)
        image, target = self.transform(image, target)
        return image.as_subclass(torch.Tensor), {k: v.as_subclass(torch.Tensor) for k, v in target.items()}


def collate(batch):
    return tuple(zip(*batch))


def loader(folder, count, cfg):
    opts = cfg["training"]
    return DataLoader(PillDataset(folder, count, cfg["augmentation"]),
                      batch_size=opts["batch"], shuffle=True, num_workers=opts["workers"],
                      collate_fn=collate, pin_memory=True)
