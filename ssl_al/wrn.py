"""Wide ResNet-28-2 (Zagoruyko & Komodakis, 2016), the 1.5M-parameter network FixMatch uses for CIFAR-10.

Details follow the common FixMatch reproductions: leaky ReLU (0.1), BatchNorm momentum 0.001,
pre-activation residual blocks, widths 16 -> 32 -> 64 -> 128.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, c_in, c_out, stride, activate_before_residual=False):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(c_in, momentum=0.001)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out, momentum=0.001)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.equal = c_in == c_out
        self.shortcut = None if self.equal else nn.Conv2d(c_in, c_out, 1, stride, 0, bias=False)
        self.abr = activate_before_residual

    def forward(self, x):
        o = F.leaky_relu(self.bn1(x), 0.1)
        if self.equal:
            inp, skip = o, x
        else:
            inp = o if self.abr else x
            skip = self.shortcut(inp)
        y = self.conv2(F.leaky_relu(self.bn2(self.conv1(inp)), 0.1))
        return skip + y


class WideResNet(nn.Module):
    def __init__(self, num_classes=10, depth=28, widen_factor=2):
        super().__init__()
        n = (depth - 4) // 6
        w = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]
        self.conv1 = nn.Conv2d(3, w[0], 3, 1, 1, bias=False)
        self.block1 = self._group(w[0], w[1], n, 1, activate_before_residual=True)
        self.block2 = self._group(w[1], w[2], n, 2)
        self.block3 = self._group(w[2], w[3], n, 2)
        self.bn = nn.BatchNorm2d(w[3], momentum=0.001)
        self.fc = nn.Linear(w[3], num_classes)
        self.feat_dim = w[3]
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="leaky_relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _group(c_in, c_out, n, stride, activate_before_residual=False):
        layers = [BasicBlock(c_in if i == 0 else c_out, c_out, stride if i == 0 else 1,
                             activate_before_residual) for i in range(n)]
        return nn.Sequential(*layers)

    def features(self, x):
        x = self.block3(self.block2(self.block1(self.conv1(x))))
        x = F.leaky_relu(self.bn(x), 0.1)
        return F.adaptive_avg_pool2d(x, 1).flatten(1)

    def forward(self, x):
        return self.fc(self.features(x))


def wrn28_2(num_classes=10):
    return WideResNet(num_classes, depth=28, widen_factor=2)


if __name__ == "__main__":
    m = wrn28_2()
    print(sum(p.numel() for p in m.parameters()) / 1e6, "M params")
    print(m(torch.randn(2, 3, 32, 32)).shape)
