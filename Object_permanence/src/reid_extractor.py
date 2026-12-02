"""
Deep Visual Appearance Feature Extractor (OSNet x1.0)
Stage 3 Implementation: Extracts 512-dimensional L2-normalized appearance embeddings
for Memory-Guided Re-Identification across long-range and curved occlusions.

Architecture matches Kaiyang Zhou et al., "Omni-Scale Feature Learning for
Person Re-Identification" (ICCV 2019 / TPAMI 2021) and loads official pretrained
`osnet_x1_0_imagenet.pth` weights offline without requiring external hub builds.
"""

import os
from collections import OrderedDict
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ConvLayer(nn.Module):
    """Convolution layer (conv + bn + relu)."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False, groups=groups
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Conv1x1(nn.Module):
    """1x1 convolution + bn + relu."""

    def __init__(self, in_channels, out_channels, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, 1, stride=stride, padding=0, bias=False, groups=groups
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Conv1x1Linear(nn.Module):
    """1x1 convolution + bn (without non-linearity)."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, stride=stride, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.bn(self.conv(x))


class LightConv3x3(nn.Module):
    """Lightweight 3x3 convolution: 1x1 (linear) + depthwise 3x3 (nonlinear)."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=False)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, stride=1, padding=1, bias=False, groups=out_channels
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return self.relu(self.bn(x))


class ChannelGate(nn.Module):
    """Channel-wise attention gate conditioned on pooled multi-scale features."""

    def __init__(self, in_channels, num_gates=None, reduction=16):
        super().__init__()
        if num_gates is None:
            num_gates = in_channels
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=True, padding=0)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(in_channels // reduction, num_gates, kernel_size=1, bias=True, padding=0)
        self.gate_activation = nn.Sigmoid()

    def forward(self, x):
        inp = x
        w = self.global_avgpool(x)
        w = self.relu(self.fc1(w))
        w = self.gate_activation(self.fc2(w))
        return inp * w


class OSBlock(nn.Module):
    """Omni-scale feature learning residual block."""

    def __init__(self, in_channels, out_channels, bottleneck_reduction=4):
        super().__init__()
        mid_channels = out_channels // bottleneck_reduction
        self.conv1 = Conv1x1(in_channels, mid_channels)
        self.conv2a = LightConv3x3(mid_channels, mid_channels)
        self.conv2b = nn.Sequential(
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
        )
        self.conv2c = nn.Sequential(
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
        )
        self.conv2d = nn.Sequential(
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
        )
        self.gate = ChannelGate(mid_channels)
        self.conv3 = Conv1x1Linear(mid_channels, out_channels)
        self.downsample = Conv1x1Linear(in_channels, out_channels) if in_channels != out_channels else None

    def forward(self, x):
        identity = x
        x1 = self.conv1(x)
        x2 = (
            self.gate(self.conv2a(x1))
            + self.gate(self.conv2b(x1))
            + self.gate(self.conv2c(x1))
            + self.gate(self.conv2d(x1))
        )
        x3 = self.conv3(x2)
        if self.downsample is not None:
            identity = self.downsample(identity)
        return F.relu(x3 + identity)


class OSNet(nn.Module):
    """Omni-Scale Network (OSNet-x1.0) outputting 512-D appearance feature embeddings."""

    def __init__(self, num_classes=1000, channels=(64, 256, 384, 512), layers=(2, 2, 2), feature_dim=512):
        super().__init__()
        self.feature_dim = feature_dim
        self.conv1 = ConvLayer(3, channels[0], 7, stride=2, padding=3)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = self._make_layer(layers[0], channels[0], channels[1], reduce_spatial_size=True)
        self.conv3 = self._make_layer(layers[1], channels[1], channels[2], reduce_spatial_size=True)
        self.conv4 = self._make_layer(layers[2], channels[2], channels[3], reduce_spatial_size=False)
        self.conv5 = Conv1x1(channels[3], channels[3])
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels[3], self.feature_dim),
            nn.BatchNorm1d(self.feature_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(self.feature_dim, num_classes)

    def _make_layer(self, layer_count, in_channels, out_channels, reduce_spatial_size):
        blocks = [OSBlock(in_channels, out_channels)]
        for _ in range(1, layer_count):
            blocks.append(OSBlock(out_channels, out_channels))
        if reduce_spatial_size:
            blocks.append(nn.Sequential(Conv1x1(out_channels, out_channels), nn.AvgPool2d(2, stride=2)))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        v = self.global_avgpool(x)
        v = v.view(v.size(0), -1)
        return self.fc(v)


def cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Computes cosine similarity between two L2-normalized embedding vectors."""
    if emb1 is None or emb2 is None:
        return 0.0
    norm1 = float(np.linalg.norm(emb1))
    norm2 = float(np.linalg.norm(emb2))
    if norm1 < 1e-8 or norm2 < 1e-8:
        return 0.0
    return float(np.dot(emb1, emb2) / (norm1 * norm2))


class DeepReIDExtractor:
    """
    GPU-accelerated OSNet-x1.0 visual feature extractor for Stage 3 Re-ID.
    Produces 512-D L2-normalized embeddings from bounding box crops.
    """

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def __init__(
        self,
        weights_path: str = "weights/reid/osnet_x1_0_imagenet.pth",
        device: str = None,
        input_size: tuple = (224, 224),
    ):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        elif str(device).isdigit():
            self.device = f"cuda:{device}" if torch.cuda.is_available() else "cpu"
        else:
            self.device = str(device)

        self.input_size = input_size  # (height, width)
        self.enabled = False
        self.model = OSNet(num_classes=1000).to(self.device)

        resolved = self._resolve_path(weights_path)
        if resolved and os.path.exists(resolved):
            ckpt = torch.load(resolved, map_location="cpu", weights_only=True)
            model_dict = self.model.state_dict()
            matched = OrderedDict()
            for k, v in ckpt.items():
                key = k[7:] if k.startswith("module.") else k
                if key in model_dict and model_dict[key].size() == v.size():
                    matched[key] = v
            model_dict.update(matched)
            self.model.load_state_dict(model_dict)
            self.model.eval()
            self.enabled = True
            print(
                f"[INFO] Initialized OSNet-x1.0 Deep Re-ID Extractor ({len(matched)}/{len(model_dict)} layers loaded) "
                f"from {resolved} on {self.device}."
            )
        else:
            raise FileNotFoundError(
                f"OSNet weights not found at '{weights_path}'. Expected local checkpoint under weights/reid/."
            )

    def _resolve_path(self, path: str) -> str:
        candidates = [
            path,
            os.path.join("Object_permanence", path),
            os.path.join(os.path.dirname(os.path.dirname(__file__)), path),
        ]
        for c in candidates:
            if c and os.path.exists(c):
                return c
        return None

    def extract_embeddings(self, frame_bgr: np.ndarray, boxes: list) -> list:
        """
        Batch-extracts L2-normalized 512-D embeddings for a list of [x1, y1, x2, y2] boxes.
        Returns a list aligned with `boxes` (None for invalid/tiny crops).
        """
        if not self.enabled or frame_bgr is None or not boxes:
            return [None] * len(boxes)

        h_img, w_img = frame_bgr.shape[:2]
        in_h, in_w = self.input_size
        batch_tensors = []
        valid_indices = []

        for idx, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            ix1 = max(0, min(w_img - 1, int(round(x1))))
            iy1 = max(0, min(h_img - 1, int(round(y1))))
            ix2 = max(0, min(w_img, int(round(x2))))
            iy2 = max(0, min(h_img, int(round(y2))))

            if (ix2 - ix1) < 8 or (iy2 - iy1) < 8:
                continue

            crop = frame_bgr[iy1:iy2, ix1:ix2]
            rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb_crop, (in_w, in_h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            normalized = (resized - self.MEAN) / self.STD
            tensor = np.transpose(normalized, (2, 0, 1))
            batch_tensors.append(tensor)
            valid_indices.append(idx)

        results = [None] * len(boxes)
        if not batch_tensors:
            return results

        batch_pt = torch.from_numpy(np.stack(batch_tensors, axis=0)).to(self.device)
        with torch.no_grad():
            feats = self.model(batch_pt)
            feats = F.normalize(feats, p=2, dim=1)
            feats_np = feats.cpu().numpy().astype(np.float32)

        for pos, box_idx in enumerate(valid_indices):
            results[box_idx] = feats_np[pos]

        return results
