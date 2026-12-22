"""Task-aligned matching for axis-aligned boxes in pixel coordinates."""

from math import pi

import torch


def ciou(a, b, eps=1e-7):
    x1, y1, x2, y2 = a.unbind(-1)
    u1, v1, u2, v2 = b.unbind(-1)
    w, h = x2 - x1, y2 - y1 + eps
    s, t = u2 - u1, v2 - v1 + eps
    intersection = ((x2.minimum(u2) - x1.maximum(u1)).clamp_min(0)
                    * (y2.minimum(v2) - y1.maximum(v1)).clamp_min(0))
    iou = intersection / (w * h + s * t - intersection + eps)
    diagonal = ((x2.maximum(u2) - x1.minimum(u1)).square()
                + (y2.maximum(v2) - y1.minimum(v1)).square() + eps)
    distance = ((u1 + u2 - x1 - x2).square() + (v1 + v2 - y1 - y2).square()) / 4
    aspect = (4 / pi ** 2) * ((s / t).atan() - (w / h).atan()).square()
    alpha = (aspect / (1 - iou + aspect + eps)).detach()
    return iou - (distance / diagonal + aspect * alpha)


@torch.no_grad()
def assign(scores, boxes, points, targets, *, single):
    """Targets are padded [batch, objects, (class, x1, y1, x2, y2)]."""
    labels, truth = targets[..., 0].long(), targets[..., 1:]
    lo, hi = truth.chunk(2, -1)
    center, half = (lo + hi) / 2, (hi - lo).clamp_min(16) / 2
    inside = ((points - (center - half).unsqueeze(2) > 1e-9)
              & ((center + half).unsqueeze(2) - points > 1e-9)).all(-1)
    inside &= truth.sum(-1, keepdim=True) > 0
    b, obj, loc = inside.nonzero(as_tuple=True)
    overlap = ciou(truth[b, obj], boxes[b, loc]).clamp_min(0)
    quality = scores[b, loc, labels[b, obj]].pow(0.5) * overlap.pow(6)
    overlaps = overlap.new_zeros(inside.shape)
    metric = quality.new_zeros(inside.shape)
    overlaps[b, obj, loc] = overlap
    metric[b, obj, loc] = quality

    indices = metric.topk(7 if single else 10, dim=-1).indices
    chosen = torch.zeros_like(inside).scatter_(2, indices, True) & inside
    best = torch.zeros_like(inside).scatter_(1, overlaps.argmax(1, keepdim=True), True)
    chosen = torch.where(chosen.sum(1, keepdim=True) > 1, best, chosen)
    if single:
        index = (metric * chosen).topk(1, dim=2).indices
        chosen &= torch.zeros_like(inside).scatter_(2, index, True)
    metric *= chosen
    scale = metric * (overlaps * chosen).amax(-1, keepdim=True) / (metric.amax(-1, keepdim=True) + 1e-9)
    batch = torch.arange(len(scores), device=scores.device)[:, None]
    matched = chosen.long().argmax(1)
    classes = labels[batch, matched]
    soft = scale.new_zeros(scores.shape).scatter_(2, classes[..., None], scale.amax(1)[..., None])
    return truth[batch, matched], soft, chosen.any(1)
