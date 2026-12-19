"""Compact FOMO (Faster Objects, More Objects) Face Detector for OpenMV Cam H7 Plus.

Input : (N, 1, 96, 96) grayscale in [0, 1]
Output: (N, 2, 12, 12) logits for [background, face] (8x spatial downsample)

Designed strictly with sequential Conv2D / DepthwiseConv2D + BatchNorm + ReLU6
layers so BatchNorm folds cleanly into Conv weights and exports directly to a
~22 KB int8 TFLite FlatBuffer v3 compatible with OpenMV firmware v4.0.1
(``tf.load(..., load_to_fb=True)`` + ``tf.segment(...)``).
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU6(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, groups: int = 1):
        super().__init__()
        self._stride = stride
        self._k = kernel_size
        # Use explicit TFLite SAME padding for stride=2 on even spatial dims so
        # PyTorch training matches OpenMV TFLM CONV_2D/DEPTHWISE_CONV_2D pixel-for-pixel.
        pad = 0 if (stride == 2 and kernel_size == 3) else (kernel_size // 2)
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._stride == 2 and self._k == 3:
            x = F.pad(x, (0, 1, 0, 1))
        return self.act(self.bn(self.conv(x)))


class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.dw = ConvBNReLU6(in_ch, in_ch, kernel_size=3, stride=stride, groups=in_ch)
        self.pw = ConvBNReLU6(in_ch, out_ch, kernel_size=1, stride=1, groups=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class FOMOFaceNet(nn.Module):
    """96x96x1 -> 12x12x2 FOMO face centroid heatmap network (~18K params)."""

    INPUT_SIZE = 96
    GRID_SIZE = 12
    NUM_CLASSES = 2

    def __init__(self, width_mult: float = 1.0):
        super().__init__()
        c1 = max(8, int(round(16 * width_mult)))
        c2 = max(16, int(round(32 * width_mult)))
        c3 = max(32, int(round(64 * width_mult)))

        self.stem = ConvBNReLU6(1, c1, kernel_size=3, stride=2)  # 96 -> 48
        self.block1 = DepthwiseSeparableBlock(c1, c2, stride=2)  # 48 -> 24
        self.block2 = DepthwiseSeparableBlock(c2, c2, stride=1)  # 24 -> 24
        self.block3 = DepthwiseSeparableBlock(c2, c3, stride=2)  # 24 -> 12
        self.block4 = DepthwiseSeparableBlock(c3, c3, stride=1)  # 12 -> 12
        self.block5 = DepthwiseSeparableBlock(c3, c3, stride=1)  # 12 -> 12
        self.head_mid = ConvBNReLU6(c3, c2, kernel_size=1, stride=1)  # 12 -> 12
        self.head_out = nn.Conv2d(c2, self.NUM_CLASSES, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.head_mid(x)
        return self.head_out(x)

    def iter_export_layers(self) -> List[Tuple[str, nn.Conv2d, nn.BatchNorm2d | None, str]]:
        """Yield sequential (name, conv, bn_or_none, activation) specs for BN-folding & TFLite export."""
        return [
            ("stem", self.stem.conv, self.stem.bn, "RELU6"),
            ("b1_dw", self.block1.dw.conv, self.block1.dw.bn, "RELU6"),
            ("b1_pw", self.block1.pw.conv, self.block1.pw.bn, "RELU6"),
            ("b2_dw", self.block2.dw.conv, self.block2.dw.bn, "RELU6"),
            ("b2_pw", self.block2.pw.conv, self.block2.pw.bn, "RELU6"),
            ("b3_dw", self.block3.dw.conv, self.block3.dw.bn, "RELU6"),
            ("b3_pw", self.block3.pw.conv, self.block3.pw.bn, "RELU6"),
            ("b4_dw", self.block4.dw.conv, self.block4.dw.bn, "RELU6"),
            ("b4_pw", self.block4.pw.conv, self.block4.pw.bn, "RELU6"),
            ("b5_dw", self.block5.dw.conv, self.block5.dw.bn, "RELU6"),
            ("b5_pw", self.block5.pw.conv, self.block5.pw.bn, "RELU6"),
            ("head_mid", self.head_mid.conv, self.head_mid.bn, "RELU6"),
            ("head_out", self.head_out, None, "NONE"),
        ]
