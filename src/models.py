from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn


def _as_sequence(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 2:
        return x.unsqueeze(-1)
    if x.ndim == 3:
        return x
    raise ValueError(f"Expected input shape [B, L] or [B, L, 1], got {tuple(x.shape)}")


class MLP(nn.Module):
    def __init__(self, lookback: int, hidden_sizes: Sequence[int] = (128, 64), dropout: float = 0.1) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = lookback
        for h in hidden_sizes:
            layers.extend([nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)])
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.squeeze(-1)
        out = self.net(x)
        return out.squeeze(-1)


class LSTMRegressor(nn.Module):
    def __init__(self, hidden_size: int = 64, num_layers: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        d = 0.0 if num_layers == 1 else dropout
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=num_layers, batch_first=True, dropout=d)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _as_sequence(x)
        y, _ = self.lstm(x)
        out = self.head(y[:, -1, :])
        return out.squeeze(-1)


class GRURegressor(nn.Module):
    def __init__(self, hidden_size: int = 64, num_layers: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        d = 0.0 if num_layers == 1 else dropout
        self.gru = nn.GRU(input_size=1, hidden_size=hidden_size, num_layers=num_layers, batch_first=True, dropout=d)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _as_sequence(x)
        y, _ = self.gru(x)
        out = self.head(y[:, -1, :])
        return out.squeeze(-1)


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, : -self.chomp_size]


class TemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.activation(out + res)


class TCN(nn.Module):
    def __init__(
        self,
        channels: Sequence[int] = (32, 32, 32, 32),
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = 1
        for i, out_ch in enumerate(channels):
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size=kernel_size, dilation=2**i, dropout=dropout))
            in_ch = out_ch
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Linear(in_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _as_sequence(x).transpose(1, 2)  # [B, 1, L]
        h = self.tcn(x)
        out = self.head(h[:, :, -1])
        return out.squeeze(-1)


class NBeatsBlock(nn.Module):
    def __init__(self, lookback: int, width: int = 128, depth: int = 4) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = lookback
        for _ in range(depth):
            layers.extend([nn.Linear(in_dim, width), nn.ReLU()])
            in_dim = width
        self.body = nn.Sequential(*layers)
        self.backcast = nn.Linear(width, lookback)
        self.forecast = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        return self.backcast(h), self.forecast(h)


class NBEATSLite(nn.Module):
    def __init__(self, lookback: int, num_blocks: int = 3, width: int = 128, depth: int = 4) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([NBeatsBlock(lookback=lookback, width=width, depth=depth) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.squeeze(-1)
        residual = x
        forecast = torch.zeros((x.size(0), 1), dtype=x.dtype, device=x.device)
        for block in self.blocks:
            backcast, block_forecast = block(residual)
            residual = residual - backcast
            forecast = forecast + block_forecast
        return forecast.squeeze(-1)


@dataclass
class ModelConfig:
    model: str
    lookback: int
    hidden_size: int = 64
    num_layers: int = 1
    dropout: float = 0.1
    nbeats_blocks: int = 3
    nbeats_width: int = 128
    nbeats_depth: int = 4


def build_model(cfg: ModelConfig) -> nn.Module:
    name = cfg.model.lower()
    if name == "mlp":
        return MLP(lookback=cfg.lookback, hidden_sizes=(cfg.hidden_size, max(cfg.hidden_size // 2, 16)), dropout=cfg.dropout)
    if name == "lstm":
        return LSTMRegressor(hidden_size=cfg.hidden_size, num_layers=cfg.num_layers, dropout=cfg.dropout)
    if name == "gru":
        return GRURegressor(hidden_size=cfg.hidden_size, num_layers=cfg.num_layers, dropout=cfg.dropout)
    if name == "tcn":
        return TCN(channels=(cfg.hidden_size,) * 4, kernel_size=3, dropout=cfg.dropout)
    if name == "nbeats":
        return NBEATSLite(lookback=cfg.lookback, num_blocks=cfg.nbeats_blocks, width=cfg.nbeats_width, depth=cfg.nbeats_depth)
    raise ValueError(f"Unsupported model type: {cfg.model}")
