import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

from pillbox4.cli import arguments, run_name
from pillbox4.dataset import configuration
from pillbox4.fasterrcnn.data import PillDataset, target_for
from pillbox4.fasterrcnn.inference import unpack
from pillbox4.fasterrcnn.model import build, restore, save
from pillbox4.fasterrcnn.trainer import lr_factor
from pillbox4.predictor import select


class BaselineTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.cfg = configuration("fasterrcnn")

    def test_cli(self):
        args = arguments("train", ["--model", "fasterrcnn"])
        self.assertEqual((args.dataset, args.epochs), ("yolo-rev", 50))
        self.assertEqual(run_name(args, "x"), "fasterrcnn-x")
        self.assertEqual(arguments("train", []).dataset, "min80")
        self.assertEqual(configuration()["evaluation"]["iou_thresholds"],
                         self.cfg["evaluation"]["iou_thresholds"])

    def test_rotation_changes_box_not_label(self):
        for sub in ("images/train", "labels/train"):
            (self.folder / sub).mkdir(parents=True)
        Image.new("RGB", (100, 80)).save(self.folder / "images/train/1.png")
        path = self.folder / "labels/train/1.txt"
        path.write_text("0 0.3 0.25 0.2 0.25\n55 0.5 0.5 0.2 0.5\n")
        ds = PillDataset(self.folder, 56, dict(self.cfg["augmentation"], rotate180=1.))
        _, target = ds[0]
        self.assertEqual(target["labels"].tolist(), [1, 56])
        self.assertEqual(target["boxes"].tolist(), [[60, 50, 80, 70], [40, 20, 60, 60]])
        path.write_text("56 0.2 0.2 0.2 0.2\n")
        with self.assertRaises(ValueError):
            target_for(path, 100, 80, 56)

    def test_postprocessing(self):
        raw = dict(boxes=torch.tensor([[2., 3., 5., 7.], [0., 1., 4., 3.]]),
                   labels=torch.tensor([2, 1]), scores=torch.tensor([0.02, 0.01]))
        boxes = unpack(raw).tolist()
        cfg = self.cfg["inference"]
        rows, used = select(boxes, (10, 9), [102, 203], cfg)
        self.assertFalse(used)
        self.assertEqual([r["category_id"] for r in rows], [203, 102])
        self.assertEqual(rows[0]["bbox"], [2, 3, 3, 4])
        self.assertEqual(select(boxes, (10, 9), [102, 203], dict(cfg, conf=.05)), (rows[:1], True))
        raw["labels"][0] = 0
        with self.assertRaises(ValueError):
            unpack(raw)

    def test_lr(self):
        self.assertEqual(lr_factor(0, 100, 2350), .001)
        self.assertEqual(lr_factor(100, 100, 2350), 1.)
        self.assertAlmostEqual(lr_factor(2350, 100, 2350), 0.)

    def test_roundtrip(self):
        model = build(56, self.cfg["inference"])
        self.assertFalse(model.backbone.body.layer1[0].conv1.weight.requires_grad)
        self.assertTrue(model.backbone.body.layer2[0].conv1.weight.requires_grad)
        path = self.folder / "best.pt"
        classes = list(range(100, 156))
        save(path, model, classes, self.cfg, 1)
        loaded, restored = restore(path)
        self.assertEqual(classes, restored)
        self.assertEqual(loaded.roi_heads.box_predictor.cls_score.out_features, 57)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(
            model.state_dict().values(), loaded.state_dict().values(), strict=True)))
