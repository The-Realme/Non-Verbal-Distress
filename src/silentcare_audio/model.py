"""Small readable 2D CNN for log-Mel input; forward returns logits."""
import torch
from torch import nn
from .config import LABELS

class LogMelCNN(nn.Module):
    def __init__(self,num_classes: int=len(LABELS),dropout: float=0.3):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(1,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(inplace=True),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(inplace=True),nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1),nn.BatchNorm2d(128),nn.ReLU(inplace=True),nn.AdaptiveAvgPool2d((1,1)))
        self.classifier=nn.Sequential(nn.Flatten(),nn.Dropout(dropout),nn.Linear(128,num_classes))
    def forward(self,x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
