"""Box / classification / L1 losses for both YOLO26n detection heads."""

import torch
from torch.nn import functional as F

from ..models.head import anchors
from .assigner import assign, ciou

NAMES = ("box_loss", "cls_loss", "l1_loss")


def branch_loss(pred, targets, gains, single):
    distances = pred["boxes"].transpose(1, 2).contiguous()
    logits = pred["scores"].transpose(1, 2).contiguous()
    points, strides = anchors(pred["feats"])
    h, w = pred["feats"][0].shape[-2:]
    size = distances.new_tensor([w, h, w, h]) * 8
    lt, rb = distances.chunk(2, -1)
    boxes = torch.cat((points - lt, points + rb), -1)
    truth, scores, mask = assign(logits.detach().sigmoid(), (boxes.detach() * strides).float(),
                                 points * strides, targets, single=single)
    normalizer = scores.sum().clamp_min(1)
    cls = F.binary_cross_entropy_with_logits(logits, scores.to(logits.dtype), reduction="sum") / normalizer
    truth = truth / strides
    pos = mask.nonzero(as_tuple=True)
    weight = scores[pos].sum(-1)
    box = ((1 - ciou(boxes[pos], truth[pos])) * weight).sum() / normalizer
    lo, hi = truth.chunk(2, -1)
    expected = torch.cat((points - lo, hi - points), -1)
    predicted = distances * strides / size
    expected = expected * strides / size
    error = F.l1_loss(predicted[pos], expected[pos], reduction="none").mean(-1)
    l1 = (error * weight).sum() / normalizer
    return torch.stack((box * gains["box"], cls * gains["cls"], l1 * gains["l1"]))


def detection_loss(pred, targets, gains, epoch, epochs):
    many = branch_loss(pred["one2many"], targets, gains, single=False)
    one = branch_loss(pred["one2one"], targets, gains, single=True)
    ratio = max(1 - epoch / max(epochs - 1, 1), 0) * (0.8 - 0.1) + 0.1
    return ((many * len(targets)) * ratio + (one * len(targets)) * (1 - ratio)).sum(), one.detach()
