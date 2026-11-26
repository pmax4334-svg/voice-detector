 
import torch
import torch.nn as nn


class MaxFeatureMap(nn.Module):
   

    def forward(self, x):
        a, b = torch.chunk(x, 2, dim=1)
        return torch.max(a, b)


def conv_mfm(c_in, c_out, k):
    return nn.Sequential(nn.Conv2d(c_in, 2 * c_out, k, padding=k // 2), MaxFeatureMap())


class LCNN(nn.Module):
    """Вхід (batch, 1, 60, кадри) – ознаки LFCC; вихід (batch,) – логіт, sigmoid(логіт) = ймовірність синтезу."""

    def __init__(self, n_features=60):
        super().__init__()
        self.features = nn.Sequential(
            conv_mfm(1, 32, 5), nn.MaxPool2d(2),
            conv_mfm(32, 32, 1), nn.BatchNorm2d(32),
            conv_mfm(32, 48, 3), nn.MaxPool2d(2), nn.BatchNorm2d(48),
            conv_mfm(48, 48, 1), nn.BatchNorm2d(48),
            conv_mfm(48, 64, 3), nn.MaxPool2d(2),
            conv_mfm(64, 64, 1), nn.BatchNorm2d(64),
            conv_mfm(64, 32, 3), nn.BatchNorm2d(32),
            conv_mfm(32, 32, 1), nn.BatchNorm2d(32),
            conv_mfm(32, 32, 3), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(32 * (n_features // 16) * 2, 160),
            MaxFeatureMap(),
            nn.BatchNorm1d(80),
            nn.Linear(80, 1),
        )

    def forward(self, x):
        x = self.features(x).flatten(1, 2)                    # (batch, канали·частоти, час)
        x = torch.cat([x.mean(dim=2), x.amax(dim=2)], dim=1)  # усереднення та максимум по часу
        return self.classifier(x).squeeze(1)
