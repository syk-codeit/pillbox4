import torch
from torch import nn


class Conv(nn.Module):
    def __init__(self, cin, cout, kernel=1, stride=1, *, groups=1, activate=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU(inplace=True) if activate else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def fuse(self):
        if isinstance(self.bn, nn.BatchNorm2d):
            self.conv = torch.nn.utils.fuse_conv_bn_eval(self.conv, self.bn)
            self.bn = nn.Identity()


class DWConv(Conv):
    def __init__(self, channels):
        super().__init__(channels, channels, 3, groups=channels)


class Concat(nn.Module):
    def forward(self, x, skip):
        return torch.cat((x, skip), dim=1)
