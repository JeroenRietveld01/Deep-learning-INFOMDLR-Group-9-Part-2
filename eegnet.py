"""
EEGNet (Lawhern et al. 2018) — PyTorch implementation for MEG 4-class
brain-state classification.

Reference: https://arxiv.org/abs/1611.08024

Architecture summary
--------------------
Input:  (B, 1, C, T)   where C=248 channels, T=samples per window
Block 1:
    Conv2d(1 -> F1, kernel=(1, kernLength), padding=same)   # temporal filters
    BatchNorm
    DepthwiseConv2d(F1 -> F1*D, kernel=(C, 1), groups=F1)   # spatial filters
    BatchNorm + ELU + AvgPool((1, 4)) + Dropout
Block 2:
    SeparableConv2d(F1*D -> F2, kernel=(1, 16))             # temporal mixing
    BatchNorm + ELU + AvgPool((1, 8)) + Dropout
Head:
    Flatten + Linear -> num_classes

Defaults (F1=8, D=2, F2=16, kernLength=fs//2) follow the paper. For our
setup with sr_target=250 Hz this gives kernLength=125. For a 1 s window
(T=250) the flattened feature size after both pools is 16 * (250//32) = 112.
For a 2 s window (T=500) it is 16 * (500//32) = 240.
"""

from __future__ import annotations

import os
import json
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class EEGNet(nn.Module):
    def __init__(
        self,
        n_channels: int = 248,
        n_samples:  int = 250,
        n_classes:  int = 4,
        F1: int = 8,
        D:  int = 2,
        F2: int | None = None,
        kern_length: int = 125,
        pool1: int = 4,
        pool2: int = 8,
        dropout: float = 0.5,
    ):
        super().__init__()
        if F2 is None:
            F2 = F1 * D

        self.n_channels  = n_channels
        self.n_samples   = n_samples
        self.kern_length = kern_length

        # ---------------- Block 1 ----------------
        # Conv2d expects input (B, 1, C, T). Temporal kernel = (1, kern_length).
        # We use 'same' padding by computing it manually because PyTorch only
        # supports padding='same' for stride=1, which is our case.
        pad_t = kern_length // 2
        self.conv_temporal = nn.Conv2d(
            in_channels=1, out_channels=F1,
            kernel_size=(1, kern_length),
            padding=(0, pad_t),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(F1)

        # Depthwise spatial filter: collapses the channel axis.
        # groups=F1 makes each temporal filter get its own D spatial filters.
        self.conv_spatial = nn.Conv2d(
            in_channels=F1, out_channels=F1 * D,
            kernel_size=(n_channels, 1),
            groups=F1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1   = nn.AvgPool2d(kernel_size=(1, pool1))
        self.drop1   = nn.Dropout(dropout)

        # ---------------- Block 2 ----------------
        # Separable conv = depthwise then pointwise.
        pad_sep = 16 // 2
        self.conv_sep_depth = nn.Conv2d(
            in_channels=F1 * D, out_channels=F1 * D,
            kernel_size=(1, 16),
            padding=(0, pad_sep),
            groups=F1 * D,
            bias=False,
        )
        self.conv_sep_point = nn.Conv2d(
            in_channels=F1 * D, out_channels=F2,
            kernel_size=(1, 1),
            bias=False,
        )
        self.bn3   = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d(kernel_size=(1, pool2))
        self.drop2 = nn.Dropout(dropout)

        # ---------------- Head ----------------
        # Figure out the flattened size with a dummy forward pass.
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            feat  = self._forward_features(dummy)
            self.feature_dim = feat.numel()
        self.classifier = nn.Linear(self.feature_dim, n_classes)

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # Block 1
        x = self.conv_temporal(x)
        x = self.bn1(x)
        x = self.conv_spatial(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.drop1(x)

        # Block 2
        x = self.conv_sep_depth(x)
        x = self.conv_sep_point(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)
        x = self.drop2(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 1, C, T) or (B, C, T) — both accepted.
        Returns logits of shape (B, n_classes).
        """
        if x.ndim == 3:
            x = x.unsqueeze(1)              # (B, C, T) -> (B, 1, C, T)
        x = self._forward_features(x)
        x = x.flatten(start_dim=1)
        x = self.classifier(x)
        return x


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MEGWindowDataset(Dataset):
    """
    Loads preprocessed .npy windows produced by preprocessing_pipeline.ipynb.

    Each item:
        x:  torch.float32 tensor of shape (1, C, T)
        y:  int label in {0..n_classes-1}

    Augmentations (applied only when `augment=True`, intended for training):
        - time_shift_max_frac: random circular time shift of up to this
          fraction of the window length (e.g. 0.2 → ±20%).
        - gaussian_noise_sigma: stddev of additive Gaussian noise.
        - channel_dropout_p: fraction of channels to zero out per sample.

    Set augment=False for val/test datasets.
    """
    def __init__(
        self,
        index_df: pd.DataFrame,
        n_channels: int = 248,
        n_samples:  int | None = None,
        augment: bool = False,
        time_shift_max_frac:  float = 0.0,
        gaussian_noise_sigma: float = 0.0,
        channel_dropout_p:    float = 0.0,
    ):
        self.df = index_df.reset_index(drop=True)
        self.n_channels = n_channels
        self.n_samples  = n_samples
        self.augment    = augment
        self.time_shift_max_frac  = time_shift_max_frac
        self.gaussian_noise_sigma = gaussian_noise_sigma
        self.channel_dropout_p    = channel_dropout_p

    def __len__(self) -> int:
        return len(self.df)

    def _apply_augment(self, x: np.ndarray) -> np.ndarray:
        """All augmentations operate on (C, T) numpy arrays."""
        if self.time_shift_max_frac > 0:
            max_shift = int(self.time_shift_max_frac * x.shape[1])
            if max_shift > 0:
                shift = np.random.randint(-max_shift, max_shift + 1)
                x = np.roll(x, shift, axis=1)
        if self.gaussian_noise_sigma > 0:
            x = x + np.random.randn(*x.shape).astype(np.float32) * self.gaussian_noise_sigma
        if self.channel_dropout_p > 0:
            mask = np.random.rand(x.shape[0]) > self.channel_dropout_p
            x = x * mask[:, None].astype(np.float32)
        return x

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        x = np.load(row['path']).astype(np.float32)  # (C, T)

        if self.n_samples is None:
            self.n_samples = x.shape[1]
        assert x.shape == (self.n_channels, self.n_samples), (
            f'unexpected window shape {x.shape} '
            f'(expected ({self.n_channels}, {self.n_samples}))'
        )

        if self.augment:
            x = self._apply_augment(x)

        x = torch.from_numpy(x).unsqueeze(0)         # (1, C, T)
        y = int(row['label'])
        return x, y


# ---------------------------------------------------------------------------
# Convenience: split-aware filtering of the preprocessed index
# ---------------------------------------------------------------------------

def load_index(preprocessed_dir: str) -> tuple[pd.DataFrame, dict]:
    """Read the index.csv and config.json produced by the preprocessing notebook."""
    idx = pd.read_csv(os.path.join(preprocessed_dir, 'index.csv'))
    with open(os.path.join(preprocessed_dir, 'config.json')) as f:
        cfg = json.load(f)
    return idx, cfg


def split_subset(index_df: pd.DataFrame, classification: str, split: str) -> pd.DataFrame:
    """Filter the master index by ('intra'/'cross') and split name."""
    mask = (index_df['classification'] == classification) & (index_df['split'] == split)
    sub  = index_df[mask].copy()
    if sub.empty:
        raise ValueError(f'no rows for classification={classification}, split={split}')
    return sub


def file_aware_train_val_split(
    train_df: pd.DataFrame,
    val_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Hold out validation by SOURCE FILE (stratified by label).
    Use this for the intra-subject regime where there is only one subject —
    splitting by subject is impossible.

    Prevents within-recording leakage from overlapping windows, but does NOT
    prevent subject leakage. Do not use for cross-subject evaluation.
    """
    rng = np.random.default_rng(seed)
    files = train_df.groupby(['source_file', 'label']).size().reset_index()
    files = files.rename(columns={0: 'n_windows'})

    val_files = []
    for label, group in files.groupby('label'):
        n_val = max(1, int(round(len(group) * val_fraction)))
        chosen = rng.choice(group['source_file'].values, size=n_val, replace=False)
        val_files.extend(chosen)
    val_files = set(val_files)

    val_df   = train_df[train_df['source_file'].isin(val_files)].copy()
    train_df = train_df[~train_df['source_file'].isin(val_files)].copy()
    return train_df, val_df


def subject_aware_train_val_split(
    train_df: pd.DataFrame,
    n_val_subjects: int = 1,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Hold out validation by SUBJECT. Use this for cross-subject evaluation:
    val accuracy will then honestly reflect ability to generalize to unseen
    subjects, matching what the test set measures.

    Picks `n_val_subjects` subjects at random and assigns every window of
    those subjects to val. Train keeps the rest.
    """
    rng = np.random.default_rng(seed)
    subjects = sorted(train_df['subject_id'].unique())
    if n_val_subjects >= len(subjects):
        raise ValueError(
            f'n_val_subjects={n_val_subjects} but only {len(subjects)} subjects available; '
            f'would leave zero training subjects'
        )
    val_subjects = set(rng.choice(subjects, size=n_val_subjects, replace=False))
    val_df   = train_df[ train_df['subject_id'].isin(val_subjects)].copy()
    train_df = train_df[~train_df['subject_id'].isin(val_subjects)].copy()
    print(f'  held out subjects for val: {sorted(val_subjects)}')
    print(f'  remaining train subjects : {sorted(set(train_df["subject_id"].unique()))}')
    return train_df, val_df


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, total_correct, total_n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss   = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss    += loss.item() * x.size(0)
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total_n       += x.size(0)
    return total_loss / total_n, total_correct / total_n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total_correct, total_n = 0.0, 0, 0
    all_preds, all_labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss   = criterion(logits, y)
        preds  = logits.argmax(dim=1)
        total_loss    += loss.item() * x.size(0)
        total_correct += (preds == y).sum().item()
        total_n       += x.size(0)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(y.cpu().numpy())
    return {
        'loss':   total_loss / total_n,
        'acc':    total_correct / total_n,
        'preds':  np.concatenate(all_preds),
        'labels': np.concatenate(all_labels),
    }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
