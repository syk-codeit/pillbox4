"""Fixed P3/P4/P5 graph. Layer numbers are also the checkpoint key prefixes."""

from torch import nn

from .block import C2PSA, C3k2, SPPF
from .conv import Concat, Conv
from .head import Detect


class YOLO26n(nn.Module):
    def __init__(self, nc):
        super().__init__()
        self.nc = nc
        self.model = nn.ModuleList([
            Conv(3, 16, 3, 2), Conv(16, 32, 3, 2), C3k2(32, 64, small=True),
            Conv(64, 64, 3, 2), C3k2(64, 128, small=True),
            Conv(128, 128, 3, 2), C3k2(128, 128),
            Conv(128, 256, 3, 2), C3k2(256, 256), SPPF(256), C2PSA(256),
            nn.Upsample(scale_factor=2, mode="nearest"), Concat(), C3k2(384, 128),
            nn.Upsample(scale_factor=2, mode="nearest"), Concat(), C3k2(256, 64),
            Conv(64, 64, 3, 2), Concat(), C3k2(192, 128),
            Conv(128, 128, 3, 2), Concat(), C3k2(384, 256, attention=True),
            Detect(nc),
        ])

    def forward(self, x, **options):
        skips = {12: 6, 15: 4, 18: 13, 21: 10}
        saved = {}
        for i, layer in enumerate(self.model):
            if i == 23:
                return layer([saved[16], saved[19], x], **options)
            x = layer(x, saved[skips[i]]) if i in skips else layer(x)
            if i in (4, 6, 10, 13, 16, 19):
                saved[i] = x

    def fuse(self):
        self.eval()
        for layer in list(self.modules()):
            if isinstance(layer, Conv):
                layer.fuse()
        return self
