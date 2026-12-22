import torch
from torch import nn
from torch.nn import functional as F

from .conv import Conv


class Bottleneck(nn.Module):
    def __init__(self, channels, expand=0.5):
        super().__init__()
        hidden = int(channels * expand)
        self.cv1 = Conv(channels, hidden, 3)
        self.cv2 = Conv(hidden, channels, 3)

    def forward(self, x):
        return x + self.cv2(self.cv1(x))


class C3k(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = channels // 2
        self.cv1 = Conv(channels, hidden)
        self.cv2 = Conv(channels, hidden)
        self.cv3 = Conv(channels, channels)
        self.m = nn.Sequential(Bottleneck(hidden, 1), Bottleneck(hidden, 1))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class Attention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.heads = channels // 64
        self.qkv = Conv(channels, 2 * channels, activate=False)
        self.proj = Conv(channels, channels, activate=False)
        self.pe = Conv(channels, channels, 3, groups=channels, activate=False)

    def forward(self, x):
        qkv = self.qkv(x).view(x.shape[0], self.heads, 128, -1)
        q, k, v = qkv.split((32, 32, 64), dim=2)
        weights = ((q * (32 ** -0.5)).transpose(-2, -1) @ k).softmax(-1)
        context = (v @ weights.transpose(-2, -1)).view_as(x)
        return self.proj(context + self.pe(v.reshape_as(x)))


class PSABlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attn = Attention(channels)
        self.ffn = nn.Sequential(Conv(channels, channels * 2), Conv(channels * 2, channels, activate=False))

    def forward(self, x):
        x = x + self.attn(x)
        return x + self.ffn(x)


class C2PSA(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.cv1 = Conv(channels, channels)
        self.cv2 = Conv(channels, channels)
        self.m = nn.Sequential(PSABlock(channels // 2))

    def forward(self, x):
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((a, self.m(b)), 1))


class C3k2(nn.Module):
    def __init__(self, cin, cout, *, small=False, attention=False):
        super().__init__()
        hidden = cout // (4 if small else 2)
        self.cv1 = Conv(cin, 2 * hidden)
        self.cv2 = Conv(3 * hidden, cout)
        if attention:
            block = nn.Sequential(Bottleneck(hidden), PSABlock(hidden))
        else:
            block = Bottleneck(hidden) if small else C3k(hidden)
        self.m = nn.ModuleList([block])

    def forward(self, x):
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((a, b, self.m[0](b)), 1))


class SPPF(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.cv1 = Conv(channels, channels // 2, activate=False)
        self.cv2 = Conv(2 * channels, channels)

    def forward(self, x):
        features = [self.cv1(x)]
        for _ in range(3):
            y = features[-1]
            if y.device.type == "cpu":
                y = F.max_pool2d(y, (1, 5), 1, (0, 2))
                y = F.max_pool2d(y, (5, 1), 1, (2, 0))
            else:
                y = F.max_pool2d(y, 5, 1, 2)
            features.append(y)
        return self.cv2(torch.cat(features, 1)) + x
