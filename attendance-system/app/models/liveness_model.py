"""Shared per-frame MobileNetV3-Small features followed by a temporal LSTM.

Adapted directly from dren712/iris-spatiotemporal-liveness-detection
(src/models/mobilenet_v3_lstm.py & src/data/preprocessing.py).
"""
import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class FramePreprocessor:
    """Resize BGR frame to 224x224 RGB and normalize with ImageNet stats."""

    def __init__(self, image_size: int = 224):
        if image_size < 1:
            raise ValueError("image_size must be positive")
        self.image_size = image_size

    def __call__(self, frame_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255.0
        mean = tensor.new_tensor(MEAN)[:, None, None]
        std = tensor.new_tensor(STD)[:, None, None]
        return (tensor - mean) / std


class MobileNetV3LSTM(nn.Module):
    """Spatio-temporal liveness classifier: [B, 16, 3, 224, 224] -> [B, 2] (Real=0, Replay=1)."""

    def __init__(
        self,
        pretrained: bool = True,
        lstm_hidden_size: int = 256,
        lstm_num_layers: int = 1,
        bidirectional: bool = False,
        dropout: float = 0.3,
        num_classes: int = 2,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        if lstm_hidden_size < 1 or lstm_num_layers < 1 or num_classes != 2 or not 0 <= dropout < 1:
            raise ValueError("Positive LSTM sizes, two classes, and 0 <= dropout < 1 are required")
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        cnn = mobilenet_v3_small(weights=weights)
        self.feature_dim = cnn.classifier[0].in_features  # 576
        self.weights_name = weights.name if weights else "None (random initialization)"
        cnn.classifier = nn.Identity()
        self.backbone = cnn
        self.lstm = nn.LSTM(
            self.feature_dim,
            lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(lstm_hidden_size * (2 if bidirectional else 1), num_classes)
        self.set_backbone_frozen(freeze_backbone)

    def set_backbone_frozen(self, frozen: bool):
        self.freeze_backbone = bool(frozen)
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(not self.freeze_backbone)
            parameter.grad = None
        self.backbone.train(self.training and not self.freeze_backbone)
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward_features(self, x_single: torch.Tensor) -> torch.Tensor:
        """Extract 576-d MobileNetV3-Small embedding for [B, 3, H, W]."""
        return self.backbone(x_single)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5 or x.shape[2] != 3 or any(d < 1 for d in x.shape):
            raise ValueError("Expected nonempty [B,T,3,H,W] tensor")
        batch, time, channels, height, width = x.shape
        features = self.backbone(x.reshape(batch * time, channels, height, width))
        features = features.reshape(batch, time, self.feature_dim)
        _, (hidden, _) = self.lstm(features)
        directions = 2 if self.lstm.bidirectional else 1
        final = hidden.reshape(self.lstm.num_layers, directions, batch, self.lstm.hidden_size)[-1]
        final = final.transpose(0, 1).reshape(batch, directions * self.lstm.hidden_size)
        return self.classifier(self.dropout(final))
