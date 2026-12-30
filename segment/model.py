"""A U-Net decoder on a ResNet-34 encoder pretrained on ImageNet."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet34_Weights, resnet34

NUM_CLASSES = 59  # mask values 0..58, background included
WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        torch.hub.set_dir(str(WEIGHTS_DIR))
        encoder = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.layers = nn.ModuleList(
            [encoder.layer1, encoder.layer2, encoder.layer3, encoder.layer4]
        )
        # (channels from below + skip channels) -> output channels
        self.decoder = nn.ModuleList(
            [
                _conv_block(512 + 256, 256),
                _conv_block(256 + 128, 128),
                _conv_block(128 + 64, 64),
                _conv_block(64 + 64, 64),
            ]
        )
        self.head = nn.Conv2d(64, NUM_CLASSES, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = [self.stem(images)]
        x = self.pool(features[0])
        for layer in self.layers:
            x = layer(x)
            features.append(x)
        x = features.pop()
        for block in self.decoder:
            skip = features.pop()
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], dim=1))
        x = self.head(x)
        return F.interpolate(x, size=images.shape[-2:], mode="bilinear", align_corners=False)
