"""AdamW warmup, accumulated gradients and exponential moving average."""

from copy import deepcopy
from math import exp

import torch
from torch import nn


class Optimizer:
    def __init__(self, model, opts, steps):
        if opts["optimizer"] != "AdamW":
            raise ValueError("Expected AdamW")
        self.cfg = opts
        self.steps = steps
        self.warmup = round(min(opts["warmup_epochs"], opts["epochs"] - 1) * steps)
        nominal = max(round(opts["nbs"] / opts["batch"]), 1)
        self.accumulate = min(nominal, steps * opts["epochs"])
        wd = opts["weight_decay"] * opts["batch"] * nominal / opts["nbs"]
        groups = {"weight": [], "bn": [], "bias": []}
        for module in model.modules():
            for name, param in module.named_parameters(recurse=False):
                kind = "bias" if name == "bias" else "bn" if isinstance(module, nn.BatchNorm2d) else "weight"
                groups[kind].append(param)
        self.opt = torch.optim.AdamW(
            [dict(params=params, kind=k, weight_decay=wd if k == "weight" else 0.)
             for k, params in groups.items()],
            lr=opts["lr0"], betas=(opts["momentum"], 0.999), fused=next(model.parameters()).is_cuda)
        self.ema = deepcopy(model).eval().requires_grad_(False)
        # A one-epoch check has only 3–4 steps on the smaller datasets.
        # Start lower so AMP can update weights before the check ends.
        initial_scale = 128. if opts["epochs"] == 1 else 65536.
        self.scaler = torch.amp.GradScaler(next(model.parameters()).device.type,
                                           init_scale=initial_scale, enabled=opts["amp"])
        self.last_step = -1
        self.updates = 0

    def schedule(self, epoch, step):
        opts = self.cfg
        fraction = min(step / self.warmup, 1.) if self.warmup else 1.
        lr = opts["lr0"] * ((1 - epoch / opts["epochs"]) * (1 - opts["lrf"]) + opts["lrf"])
        for group in self.opt.param_groups:
            start = opts["warmup_bias_lr"] if group["kind"] == "bias" else 0.
            group["lr"] = start * (1 - fraction) + lr * fraction
        return round(1 + fraction * (self.accumulate - 1))

    def backward(self, model, loss, epoch, index):
        step = epoch * self.steps + index
        interval = self.schedule(epoch, step)
        self.scaler.scale(loss).backward()
        if step - self.last_step < interval:
            return
        self.scaler.unscale_(self.opt)
        nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        scale = self.scaler.get_scale()
        self.scaler.step(self.opt)
        self.scaler.update()
        self.opt.zero_grad(set_to_none=True)
        self.last_step = step
        # A scale drop means AMP discarded this window. Start fresh without advancing EMA.
        if self.scaler.get_scale() < scale:
            return
        self.updates += 1
        decay = 0.9999 * (1 - exp(-self.updates / 2000))
        current = model.state_dict()
        for key, value in self.ema.state_dict().items():
            if value.is_floating_point():
                value.mul_(decay).add_(current[key].detach(), alpha=1 - decay)
