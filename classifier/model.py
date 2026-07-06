"""
Model architectures for the deepfake/face-manipulation classifier.

Two options, both real and instantiable right now:

1. `SimpleForensicCNN` -- a small custom CNN trained fully from scratch.
   No pretrained weights of any kind required. This is the honest
   default for this sandbox: it will train end-to-end on whatever
   labeled face-crop data you point it at (FF++ / DFDC / Celeb-DF, once
   extracted into the convention dataset.py expects).

2. `BackboneClassifier` -- wraps a torchvision backbone (ResNet18 or
   EfficientNet-B0) for transfer learning. By default it is built with
   `weights=None` (random init) because torchvision's pretrained weights
   download from download.pytorch.org, which this sandbox cannot reach.
   If you run this code in an environment with normal internet access,
   pass `pretrained=True` to fine-tune from ImageNet weights instead --
   the architecture code itself does not change.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SimpleForensicCNN(nn.Module):
    """
    Small conv-net sized for face-crop inputs (default 224x224x3).
    ~1.2M parameters -- light enough to train on CPU for experimentation,
    though a GPU is strongly recommended for a real run across FF++/DFDC.
    """

    def __init__(self, num_classes: int = 2, in_channels: int = 3):
        super().__init__()

        def block(c_in, c_out, stride=2):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, kernel_size=3, stride=stride, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(in_channels, 32),   # 224 -> 112
            block(32, 64),            # 112 -> 56
            block(64, 128),           # 56 -> 28
            block(128, 256),          # 28 -> 14
            block(256, 256),          # 14 -> 7
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


class BackboneClassifier(nn.Module):
    """
    Transfer-learning wrapper around a torchvision backbone.

    pretrained=True requires internet access to download ImageNet
    weights from download.pytorch.org at construction time -- this will
    raise a clear error in network-restricted environments rather than
    silently falling back, so you know exactly why it failed.
    """

    SUPPORTED = ("resnet18", "efficientnet_b0")

    def __init__(self, backbone: str = "resnet18", num_classes: int = 2, pretrained: bool = False):
        super().__init__()
        if backbone not in self.SUPPORTED:
            raise ValueError(f"backbone must be one of {self.SUPPORTED}, got {backbone!r}")

        import torchvision.models as tvm

        if backbone == "resnet18":
            weights = tvm.ResNet18_Weights.DEFAULT if pretrained else None
            net = tvm.resnet18(weights=weights)
            in_features = net.fc.in_features
            net.fc = nn.Linear(in_features, num_classes)
        else:  # efficientnet_b0
            weights = tvm.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            net = tvm.efficientnet_b0(weights=weights)
            in_features = net.classifier[-1].in_features
            net.classifier[-1] = nn.Linear(in_features, num_classes)

        self.net = net
        self.backbone_name = backbone
        self.pretrained = pretrained

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(architecture: str = "simple_cnn", pretrained: bool = False) -> nn.Module:
    """Factory used by both train.py and infer.py so they always agree on architecture wiring."""
    if architecture == "simple_cnn":
        return SimpleForensicCNN()
    if architecture in BackboneClassifier.SUPPORTED:
        return BackboneClassifier(backbone=architecture, pretrained=pretrained)
    raise ValueError(f"Unknown architecture {architecture!r}. Options: simple_cnn, {', '.join(BackboneClassifier.SUPPORTED)}")


if __name__ == "__main__":
    # Smoke test: confirm every architecture actually constructs and runs
    # a forward pass, with no internet/dataset required.
    dummy = torch.randn(2, 3, 224, 224)
    for arch in ("simple_cnn", "resnet18", "efficientnet_b0"):
        model = build_model(arch, pretrained=False)
        out = model(dummy)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"{arch:16s} params={n_params:>10,d}  output_shape={tuple(out.shape)}")
