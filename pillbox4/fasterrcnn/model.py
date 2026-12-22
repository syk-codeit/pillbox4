"""ResNet-50 FPN v2 with a 1-based PillBox4 predictor and a background class."""

import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from ..dataset import digest

FORMAT = "pillbox4.fasterrcnn.r50-fpn-v2.v1"


def build(count, inference, initial=None):
    # Load the exact COCO_V1 tensors offline, then replace both predictor projections.
    model = fasterrcnn_resnet50_fpn_v2(
        weights=None, weights_backbone=None, num_classes=91,
        min_size=inference["min_size"], max_size=inference["max_size"],
        box_score_thresh=inference["conf"], box_nms_thresh=inference["iou"],
        box_detections_per_img=inference["max_det"])
    if initial is not None:
        model.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True))
    # torchvision's pretrained v2 factory trains layers 2–4. With weights=None
    # the factory would otherwise unfreeze the entire backbone.
    for name, param in model.backbone.body.named_parameters():
        param.requires_grad_(name.startswith(("layer2.", "layer3.", "layer4.")))
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, count + 1)
    return model


def initialize(root, count, cfg):
    path = root / cfg["model"]["weights"]
    if digest(path) != cfg["model"]["sha256"]:
        raise ValueError("Unexpected Faster R-CNN COCO_V1 weights")
    return build(count, cfg["inference"], path)


def save(path, model, classes, cfg, epoch):
    temporary = path.with_suffix(".tmp")
    torch.save(dict(format=FORMAT, class_ids=classes, state_dict=model.state_dict(),
                    epoch=epoch, config=cfg), temporary)
    temporary.replace(path)


def restore(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != FORMAT:
        raise ValueError("Expected a Faster R-CNN ResNet50 FPN v2 checkpoint")
    ids = data["class_ids"]
    if len(ids) not in (56, 118) or len(set(ids)) != len(ids) or not all(type(i) is int for i in ids):
        raise ValueError("Invalid Faster R-CNN categories")
    model = build(len(ids), data["config"]["inference"])
    model.load_state_dict(data["state_dict"])
    return model.eval(), ids
