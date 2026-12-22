import unittest
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from pillbox4.checkpoint import checkpoint, initialize, restore
from pillbox4.yolo26.data.augmentations import augment, mosaic
from pillbox4.dataset import configuration
from pillbox4.yolo26.inference import filter_boxes, letterbox
from pillbox4.yolo26.losses.detection import detection_loss
from pillbox4.yolo26.models.yolo26n import YOLO26n
from pillbox4.yolo26.optimization import Optimizer


class NativeTests(unittest.TestCase):
    def test_transfer_and_roundtrip(self):
        with TemporaryDirectory() as folder:
            weights = Path(folder) / "init.pt"
            init = YOLO26n(80)
            torch.save(checkpoint(init, range(80)), weights)
            for nc in (56, 118):
                model = initialize(weights, nc).eval()
                self.assertEqual(len(model.state_dict()), 708)
                self.assertEqual(model.model[-1].one2one_cv3[0][-1].weight.shape[:2], (nc, 80))
                self.assertTrue(torch.equal(init.model[0].conv.weight, model.model[0].conv.weight))
                ids = list(range(200, 200 + nc))
                saved = Path(folder) / "best.pt"
                torch.save(checkpoint(model, ids), saved)
                loaded, classes = restore(saved)
                self.assertEqual(ids, classes)
                x = torch.rand(1, 3, 96, 128)
                with torch.no_grad():
                    for mode in (True, False):
                        a = model(x, end2end=mode)
                        b = loaded.eval()(x, end2end=mode)
                        self.assertTrue(torch.equal(a, b))
                corrupt = checkpoint(model, ids)
                del corrupt["state_dict"]["model.0.conv.weight"]
                torch.save(corrupt, saved)
                with self.assertRaises(RuntimeError):
                    restore(saved)

    def test_independent_class_projections(self):
        with TemporaryDirectory() as folder:
            weights = Path(folder) / "init.pt"
            torch.save(checkpoint(YOLO26n(80), range(80)), weights)
            for nc in (56, 118):
                head = initialize(weights, nc).model[-1]
                for stride, many, one in zip((8, 16, 32), head.cv3, head.one2one_cv3, strict=True):
                    with self.subTest(nc=nc, stride=stride):
                        self.assertFalse(torch.equal(many[-1].weight, one[-1].weight))
                        for layer in (many[-1], one[-1]):
                            self.assertEqual(layer.weight.shape[:2], (nc, 80))
                            prior = log(5 / nc / (640 / stride) ** 2)
                            torch.testing.assert_close(layer.bias, torch.full_like(layer.bias, prior))

    def test_amp_initial_scale_only_lowered_for_one_epoch(self):
        cfg = configuration()["training"]
        for epochs, scale in ((1, 128.), (50, 65536.), (100, 65536.)):
            with self.subTest(epochs=epochs):
                model = torch.nn.Linear(1, 1)
                opt = Optimizer(model, dict(cfg, epochs=epochs, amp=True), steps=12)
                self.assertEqual(opt.scaler.get_scale(), scale)

    def test_amp_skips_overflow_then_resumes_after_accumulation(self):
        model = torch.nn.Linear(1, 1)
        cfg = dict(configuration()["training"], amp=False, warmup_epochs=0, batch=16, nbs=32)
        opt = Optimizer(model, cfg, steps=4)
        opt.scaler = torch.amp.GradScaler("cpu", init_scale=8., growth_interval=1)
        x = torch.ones(1, 1)
        # Make an accidental EMA update visible even before the first optimizer step.
        with torch.no_grad():
            model.weight.add_(1.)
        before = model.weight.detach().clone()
        ema = opt.ema.weight.clone()
        opt.backward(model, model(x).sum(), 0, 0)
        hook = model.weight.register_hook(lambda grad: torch.full_like(grad, float("inf")))
        opt.backward(model, model(x).sum(), 0, 1)
        hook.remove()
        self.assertEqual(opt.scaler.get_scale(), 4.)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertEqual(opt.updates, 0)
        self.assertTrue(torch.equal(model.weight, before))
        self.assertTrue(torch.equal(opt.ema.weight, ema))

        opt.backward(model, model(x).sum(), 0, 2)
        self.assertEqual(opt.updates, 0)
        opt.backward(model, model(x).sum(), 0, 3)
        self.assertEqual(opt.scaler.get_scale(), 8.)
        self.assertEqual(opt.updates, 1)
        self.assertFalse(torch.equal(model.weight, before))
        self.assertFalse(torch.equal(opt.ema.weight, ema))

    def test_training_step_and_empty_targets(self):
        model = YOLO26n(56)
        cfg = configuration()
        opt = Optimizer(model, dict(cfg["training"], amp=False), 12)
        x = torch.rand(2, 3, 128, 128)
        before = model.model[0].conv.weight.clone()
        for step in (0, 1):
            labels = torch.zeros(2, 1, 5)
            if step == 0:
                labels[0, 0] = torch.tensor([55, 10, 12, 85, 78])
            loss, parts = detection_loss(model(x), labels, cfg["loss"], step, 50)
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(len(parts), 3)
            opt.backward(model, loss, 0, step)
        self.assertFalse(torch.equal(before, opt.ema.model[0].conv.weight))

    def test_filter_and_scale(self):
        photo = np.zeros((80, 40, 3), dtype=np.uint8)
        image, transform = letterbox(photo, 160, False)
        self.assertEqual(image.shape, (160, 160, 3))
        pred = torch.tensor([[80, 80, 40, 60, .8, .1], [80, 80, 40, 60, .6, .1],
                             [80, 80, 40, 60, .3, .7]]).T
        boxes = filter_boxes(pred, .05, .5, 20, (80, 40), transform)
        self.assertEqual(boxes[:, 5].tolist(), [0, 1])
        self.assertEqual(boxes[0, :4].tolist(), [10, 25, 30, 55])
        self.assertEqual(filter_boxes(pred, .9, .5, 20, (80, 40), transform).shape, (0, 6))

    def test_mosaic_and_flip(self):
        opts = dict(configuration()["augmentation"], fliplr=1., translate=0., scale=0.)
        photo = np.zeros((64, 64, 3), dtype=np.uint8)
        label = np.array([[4, 4, 4, 26, 18]], dtype=np.float32)
        _, flipped = augment(photo, label.copy(), 64, opts)
        self.assertEqual(flipped.tolist(), [[4, 38, 4, 60, 18]])
        canvas, rows = mosaic([(photo, label.copy()) for _ in range(4)], 64)
        image, targets = augment(canvas, rows, 64, opts)
        self.assertEqual(image.shape, photo.shape)
        self.assertTrue((targets[:, 0] == 4).all())
        self.assertTrue(((targets[:, 1:] >= 0) & (targets[:, 1:] <= 64)).all())
