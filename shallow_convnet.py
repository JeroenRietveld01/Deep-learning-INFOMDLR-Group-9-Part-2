from __future__ import annotations
import torch
import torch.nn as nn


def _safe_log(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.log(torch.clamp(x, min=eps))


def _square(x: torch.Tensor) -> torch.Tensor:
    return x * x


class ShallowConvNet(nn.Module):
    def __init__(
        self,
        n_channels:   int = 248,
        n_samples:    int = 500,
        n_classes:    int = 4,
        F:            int = 40,
        kernel_time:  int = 25,
        pool_time:    int = 75,
        pool_stride:  int = 15,
        dropout:      float = 0.5,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_samples  = n_samples

        # Temporal conv (no padding — matches the original paper).
        self.conv_temporal = nn.Conv2d(
            in_channels=1, out_channels=F,
            kernel_size=(1, kernel_time),
            bias=False,
        )

        # Spatial conv: collapses the channel axis. Bias absorbed into BN.
        self.conv_spatial = nn.Conv2d(
            in_channels=F, out_channels=F,
            kernel_size=(n_channels, 1),
            bias=False,
        )
        self.bn = nn.BatchNorm2d(F)

        # Square -> mean pool -> log -> dropout
        self.pool = nn.AvgPool2d(
            kernel_size=(1, pool_time),
            stride=(1, pool_stride),
        )
        self.drop = nn.Dropout(dropout)

        # Determine flattened feature size via a dummy forward pass.
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            feat  = self._forward_features(dummy)
            self.feature_dim = feat.numel()
        self.classifier = nn.Linear(self.feature_dim, n_classes)

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_temporal(x)        # (B, F, C, T-k+1)
        x = self.conv_spatial(x)         # (B, F, 1, T-k+1)
        x = self.bn(x)
        x = _square(x)
        x = self.pool(x)                 # (B, F, 1, pooled)
        x = _safe_log(x)
        x = self.drop(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 1, C, T) or (B, C, T). Returns logits (B, n_classes).
        """
        if x.ndim == 3:
            x = x.unsqueeze(1)
        x = self._forward_features(x)
        x = x.flatten(start_dim=1)
        x = self.classifier(x)
        return x
