import torch
from torch import nn
from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights
from common import ROOT
from src.models.mobilenet_v3_lstm import MobileNetV3LSTM

class TemporalMeanPooling(nn.Module):
 def __init__(self,pretrained=True):
  super().__init__()
  self.backbone=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
  self.feature_dim=self.backbone.classifier[0].in_features
  self.backbone.classifier=nn.Identity()
  self.dropout=nn.Dropout(.3);self.classifier=nn.Linear(self.feature_dim,2)
  self.set_backbone_frozen(True)
 def set_backbone_frozen(self,frozen):
  self.freeze_backbone=frozen
  for p in self.backbone.parameters():p.requires_grad_(not frozen)
  self.backbone.train(self.training and not frozen)
 def train(self,mode=True):
  super().train(mode)
  if self.freeze_backbone:self.backbone.eval()
  return self
 def forward(self,x):
  if x.ndim!=5 or x.shape[2]!=3 or min(x.shape)<1:raise ValueError('Expected nonempty [B,T,3,H,W]')
  b,t,c,h,w=x.shape
  features=self.backbone(x.reshape(b*t,c,h,w)).reshape(b,t,self.feature_dim)
  return self.classifier(self.dropout(features.mean(dim=1)))

def build(kind,pretrained=True):
 if kind=='A_mean':return TemporalMeanPooling(pretrained)
 if kind=='B_lstm':return MobileNetV3LSTM(pretrained=pretrained,lstm_hidden_size=256,lstm_num_layers=1,bidirectional=False,dropout=.3,freeze_backbone=True)
 raise ValueError(kind)
