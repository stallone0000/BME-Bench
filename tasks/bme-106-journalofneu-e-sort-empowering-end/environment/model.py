# GPL-3.0. Modified 2026-12-30 for a compact CPU array and target readout.
import torch
import torch.nn as nn


class backbone(nn.Module):
    def __init__(self) -> None:
        super(backbone, self).__init__()
        self.temporal_filter1 = nn.Sequential(
            nn.Linear(60, 8),
            nn.BatchNorm1d(16),
            nn.ReLU(),
        )
        self.temporal_filter2 = nn.Sequential(
            nn.Linear(8, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
        )
        self.spatial_filter1 = nn.Sequential(
            nn.Linear(16*16, 48),
            nn.BatchNorm1d(48),
            nn.ReLU(),
        )

    def forward(self, x):
        B, T, C = x.shape
        x = x.permute([0,2,1])
        x = self.temporal_filter1(x)
        x = self.temporal_filter2(x)
        x = x.reshape(B, -1)
        x = self.spatial_filter1(x)
        return x

    def model_fix_para(self, mode='tf'):
        for param in self.temporal_filter1.parameters():
            param.requires_grad = False
        for param in self.temporal_filter2.parameters():
            param.requires_grad = False


class classifier(nn.Module):
    def __init__(self, num_class: int) -> None:
        super(classifier, self).__init__()
        self.num_class = num_class
        self.fc = nn.Sequential(
            nn.Linear(48, self.num_class),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.fc(x)
        return x


class Target(classifier):
    def __init__(self, count):
        super().__init__(count)

    # EDIT BELOW
    def forward(self, templates, noise, geometry, samples, centers, clips, features):
        import numpy as np
        # No-signal starter. Replace this estimate.
        return np.full((len(centers), 33, self.num_class), -30.0, dtype=np.float32)
