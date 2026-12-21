from copy import deepcopy
from math import log

import torch
from torch import nn

from .conv import Conv, DWConv

STRIDES = (8, 16, 32)
CLASS_WIDTH = 80  # Intermediate feature channels retained from pretraining.


def anchors(features):
    centers, scales = [], []
    for x, stride in zip(features, STRIDES, strict=True):
        h, w = x.shape[-2:]
        y, z = (torch.arange(n, device=x.device, dtype=x.dtype) + 0.5 for n in (h, w))
        gy, gx = torch.meshgrid(y, z, indexing="ij")
        centers.append(torch.stack((gx, gy), -1).reshape(-1, 2))
        scales.append(x.new_full((h * w, 1), stride))
    return torch.cat(centers), torch.cat(scales)


class Detect(nn.Module):
    def __init__(self, nc):
        super().__init__()
        self.nc = nc
        channels = (64, 128, 256)
        self.cv2 = nn.ModuleList(nn.Sequential(
            Conv(c, 16, 3), Conv(16, 16, 3), nn.Conv2d(16, 4, 1)
        ) for c in channels)
        self.cv3 = nn.ModuleList(nn.Sequential(
            nn.Sequential(DWConv(c), Conv(c, CLASS_WIDTH)),
            nn.Sequential(DWConv(CLASS_WIDTH), Conv(CLASS_WIDTH, CLASS_WIDTH)),
            nn.Conv2d(CLASS_WIDTH, nc, 1)
        ) for c in channels)
        self.one2one_cv2 = deepcopy(self.cv2)
        self.one2one_cv3 = deepcopy(self.cv3)
        for i, stride in enumerate(STRIDES):
            # The class projections start independently but use the same prior.
            self.one2one_cv3[i][-1].reset_parameters()
            for boxes, scores in ((self.cv2, self.cv3), (self.one2one_cv2, self.one2one_cv3)):
                nn.init.constant_(boxes[i][-1].bias, 2.0)
                nn.init.constant_(scores[i][-1].bias, log(5 / nc / (640 / stride) ** 2))

    @staticmethod
    def branch(xs, boxes, scores):
        def apply(layers):
            return torch.cat([layer(x).flatten(2) for x, layer in zip(xs, layers, strict=True)], 2)
        return dict(boxes=apply(boxes), scores=apply(scores), feats=xs)

    def forward(self, features, *, end2end=False, max_det=300, raw=False):
        if raw or self.training:
            return {
                "one2many": self.branch(features, self.cv2, self.cv3),
                "one2one": self.branch([x.detach() for x in features], self.one2one_cv2, self.one2one_cv3),
            }
        if end2end:
            pred = self.branch(features, self.one2one_cv2, self.one2one_cv3)
        else:
            pred = self.branch(features, self.cv2, self.cv3)
        points, strides = anchors(features)
        lt, rb = pred["boxes"].chunk(2, 1)
        lo, hi = points.T - lt, points.T + rb
        scores = pred["scores"].sigmoid()
        if not end2end:
            boxes = torch.cat(((lo + hi) / 2, hi - lo), 1) * strides.T
            return torch.cat((boxes, scores), 1)
        boxes = torch.cat((lo, hi), 1) * strides.T
        scores = scores.transpose(1, 2)
        k = min(max_det, scores.shape[1])
        idx = scores.amax(-1).topk(k).indices
        batch = torch.arange(scores.shape[0], device=scores.device)[:, None]
        values, ranks = scores[batch, idx].flatten(1).topk(k)
        selected = idx.gather(1, ranks // self.nc)
        return torch.cat((boxes.transpose(1, 2)[batch, selected], values[..., None],
                          (ranks % self.nc).float()[..., None]), -1)
