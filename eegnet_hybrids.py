import torch
import torch.nn as nn

class EEGNetBlock(nn.Module):
    def __init__(
        self,
        n_channels: int = 248,
        F1: int = 8,
        D: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        self.temporal_conv = nn.Conv2d(
            1, F1, (1, 125), padding=(0, 62), bias=False
        )

        self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise_conv = nn.Conv2d(
            F1,
            F1 * D,
            (n_channels, 1),
            groups=F1,
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(F1 * D)

        self.elu = nn.ELU()
        self.pool = nn.AvgPool2d((1, 4))
        self.drop = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn1(self.temporal_conv(x))
        x = self.bn2(self.depthwise_conv(x))
        x = self.drop(self.pool(self.elu(x)))

        return x # (B, F1*D, 1, T//4)
    

# ===========================
# EEGNet + LSTM
# ===========================

class EEGNetLSTM(nn.Module):
    """
    
    """
    def __init__(
        self,
        n_channels: int = 248,
        n_classes: int = 4,
        F1: int = 8,
        D: int = 2,
        lstm_hidden: int = 32,
        lstm_layers: int = 1,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        self.block1 = EEGNetBlock(n_channels, F1, D, dropout)

        self.lstm = nn.LSTM(
            input_size=F1 * D,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_hidden * 2, n_classes)  # *2 for bidirectional

    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Block 1
        x = self.block1(x)                      # (B, F1*D, 1, T//4)
 
        # Reshape to sequence: (B, T//4, F1*D)
        x = x.squeeze(2).permute(0, 2, 1)
 
        # LSTM — use last timestep output
        x, _ = self.lstm(x)                     # (B, T//4, lstm_hidden*2)
        x = x[:, -1, :]                         # (B, lstm_hidden*2)
 
        x = self.drop(x)
        return self.fc(x)                        # (B, n_classes)
 
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# ===========================
# EEGNet + Attention
# ===========================

class EEGNetAttention(nn.Module):
    def __init__(
        self,
        n_channels: int = 248,
        n_classes: int = 4,
        F1: int = 8,
        D: int = 2,
        n_heads: int = 4,
        pool_kernel: int = 8,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
 
        embed_dim = F1 * D  # 16 by default — must be divisible by n_heads
 
        if embed_dim % n_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by n_heads ({n_heads})"
            )
 
        self.block1 = EEGNetBlock(n_channels, F1, D, dropout)
 
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.pool = nn.AvgPool1d(kernel_size=pool_kernel)
        self.drop = nn.Dropout(dropout)
 
        # Compute flattened size after pooling: floor(T//4 / pool_kernel) * embed_dim
        # Default: floor(125 / 8) = 15 → 15 * 16 = 240
        t_after_block1 = 500 // 4          # 125
        t_after_pool = t_after_block1 // pool_kernel  # 15
        self.fc = nn.Linear(t_after_pool * embed_dim, n_classes)
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Block 1
        x = self.block1(x)                      # (B, F1*D, 1, T//4)
 
        # Reshape to sequence: (B, T//4, embed_dim)
        x = x.squeeze(2).permute(0, 2, 1)
 
        # Self-attention with residual connection
        attn_out, _ = self.attn(x, x, x)
        x = self.norm(x + attn_out)             # (B, T//4, embed_dim)
 
        # Pool time dimension + flatten
        x = x.permute(0, 2, 1)                  # (B, embed_dim, T//4)
        x = self.pool(x)                         # (B, embed_dim, T//4//pool_kernel)
        x = x.flatten(1)                         # (B, embed_dim * reduced_T)
 
        x = self.drop(x)
        return self.fc(x)                        # (B, n_classes)
 
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# Sanity check
if __name__ == "__main__":
    B, C, T = 8, 248, 500
    x = torch.randn(B, 1, C, T)
 
    lstm_model = EEGNetLSTM()
    attn_model = EEGNetAttention()
 
    out_lstm = lstm_model(x)
    out_attn = attn_model(x)
 
    print(f"EEGNetLSTM      | output: {out_lstm.shape} | params: {lstm_model.count_parameters():,}")
    print(f"EEGNetAttention | output: {out_attn.shape} | params: {attn_model.count_parameters():,}")

# Output:

# EEGNetLSTM      | output: torch.Size([8, 4]) | params: 18,076
# EEGNetAttention | output: torch.Size([8, 4]) | params: 7,100