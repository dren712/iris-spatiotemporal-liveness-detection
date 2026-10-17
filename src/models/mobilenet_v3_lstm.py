"""Shared per-frame MobileNetV3-Small features followed by a temporal LSTM."""
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


class MobileNetV3LSTM(nn.Module):
    def __init__(self, pretrained=True, lstm_hidden_size=256, lstm_num_layers=1,
                 bidirectional=False, dropout=0.3, num_classes=2,
                 freeze_backbone=True):
        super().__init__()
        if lstm_hidden_size < 1 or lstm_num_layers < 1 or num_classes != 2 or not 0 <= dropout < 1:
            raise ValueError('Positive LSTM sizes, two classes, and 0 <= dropout < 1 are required')
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        cnn = mobilenet_v3_small(weights=weights)
        # torchvision's first classifier layer receives the globally pooled vector.
        self.feature_dim = cnn.classifier[0].in_features
        self.weights_name = weights.name if weights else 'None (random initialization)'
        cnn.classifier = nn.Identity()
        self.backbone = cnn
        self.lstm = nn.LSTM(self.feature_dim, lstm_hidden_size, num_layers=lstm_num_layers,
                            batch_first=True, bidirectional=bidirectional, dropout=0.0)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(lstm_hidden_size * (2 if bidirectional else 1), num_classes)
        self.set_backbone_frozen(freeze_backbone)

    def set_backbone_frozen(self, frozen):
        """Freeze both parameters and BatchNorm state; clear stale gradients."""
        self.freeze_backbone = bool(frozen)
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(not self.freeze_backbone)
            parameter.grad = None
        self.backbone.train(self.training and not self.freeze_backbone)
        return self

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, x):
        if x.ndim != 5 or x.shape[2] != 3 or any(d < 1 for d in x.shape):
            raise ValueError('Expected nonempty [B,T,3,H,W] tensor')
        batch, time, channels, height, width = x.shape
        # One CNN, one batched call, and shared weights for every frame.
        features = self.backbone(x.reshape(batch * time, channels, height, width))
        features = features.reshape(batch, time, self.feature_dim)
        _, (hidden, _) = self.lstm(features)
        # Last layer's final hidden state; both directions if explicitly enabled.
        directions = 2 if self.lstm.bidirectional else 1
        final = hidden.reshape(self.lstm.num_layers, directions, batch, self.lstm.hidden_size)[-1]
        final = final.transpose(0, 1).reshape(batch, directions * self.lstm.hidden_size)
        return self.classifier(self.dropout(final))


def build_model(config):
    """Reuse Phase 2 config while checking model/data shape settings agree."""
    settings = dict(config['model'])
    if settings.pop('backbone') != 'mobilenet_v3_small':
        raise ValueError('This phase supports mobilenet_v3_small only')
    for key in ('sequence_length', 'image_size'):
        if settings.pop(key) != config['data'][key]:
            raise ValueError(f'Model and data {key} must agree')
    return MobileNetV3LSTM(**settings)
