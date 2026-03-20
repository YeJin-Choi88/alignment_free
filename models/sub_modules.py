import torch
import torch.nn as nn

class LearnableDecomposition(nn.Module):
    def __init__(self, channels=1):
        super().__init__()
        self.base_filter = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False)
        nn.init.constant_(self.base_filter.weight, 1.0 / 25.0)

    def forward(self, x):
        x_base = self.base_filter(x)
        x_detail = x - x_base
        return x_base, x_detail

class SelectionAttention(nn.Module):
    def __init__(self, in_channels=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, img1, img2):
        combined = torch.cat([img1, img2], dim=1)
        return self.net(combined)