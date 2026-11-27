from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tvm

NUM_CLASSES = 4


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, widths=(32, 64, 128, 256)):
        super().__init__()
        layers, c_in = [], 3
        for c_out in widths:
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                       nn.BatchNorm2d(c_out), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(c_in, num_classes)

    def forward(self, x):
        return self.classifier(torch.flatten(self.pool(self.features(x)), 1))


ARCHS = ("cnn", "resnet18", "efficientnet_b0", "mobilenet_v3_small")


def build_model(arch: str, num_classes: int = NUM_CLASSES) -> nn.Module:
    if arch == "cnn":
        return CustomCNN(num_classes)
    if arch == "resnet18":
        m = tvm.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if arch == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    if arch == "mobilenet_v3_small":
        m = tvm.mobilenet_v3_small(weights=None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
        return m
    raise ValueError(f"Arsitektur tidak dikenal: {arch}. Pilihan: {ARCHS}")
