from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .data import MinMaxScaler11, load_xtrain, make_windows, recursive_holdout_split, save_scaler
from .models import ModelConfig, build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def recursive_forecast_scaled(model: nn.Module, history_scaled: np.ndarray, steps: int, lookback: int, device: torch.device) -> np.ndarray:
    model.eval()
    window = history_scaled[-lookback:].astype(np.float32).copy()
    preds: list[float] = []
    with torch.no_grad():
        for _ in range(steps):
            x = torch.from_numpy(window[-lookback:]).to(device).view(1, lookback)
            y = model(x).item()
            preds.append(float(y))
            window = np.append(window, y).astype(np.float32)
    return np.asarray(preds, dtype=np.float32)


def compute_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=np.float32).reshape(-1)
    target = np.asarray(target, dtype=np.float32).reshape(-1)
    mae = float(np.mean(np.abs(pred - target)))
    mse = float(np.mean((pred - target) ** 2))
    return {"mae": mae, "mse": mse}


def build_loader(train_scaled: np.ndarray, lookback: int, batch_size: int, rollout_horizon: int) -> DataLoader:
    x, y = make_windows(train_scaled, lookback=lookback, horizon=rollout_horizon)
    ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)


def scheduled_sampling_rollout_loss(
    model: nn.Module,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    sched_prob: float,
) -> torch.Tensor:
    """
    y_batch shape: [B, H], predicts H steps recursively.
    """
    bsz, lookback = x_batch.shape
    horizon = y_batch.shape[1]
    window = x_batch
    preds = []
    for t in range(horizon):
        pred_t = model(window)
        preds.append(pred_t)
        if t < horizon - 1:
            gt_next = y_batch[:, t]
            use_pred = (torch.rand(bsz, device=x_batch.device) < sched_prob).float()
            mixed = use_pred * pred_t.detach() + (1.0 - use_pred) * gt_next
            window = torch.cat([window[:, 1:], mixed.unsqueeze(-1)], dim=1)
    preds_tensor = torch.stack(preds, dim=1)
    return nn.functional.mse_loss(preds_tensor, y_batch)


def train(args: argparse.Namespace) -> dict[str, float]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    series = load_xtrain(args.xtrain)
    split = recursive_holdout_split(series, holdout_size=args.holdout_size)

    scaler = MinMaxScaler11().fit(split.train)
    train_scaled = scaler.transform(split.train).reshape(-1)
    holdout_scaled = scaler.transform(split.holdout).reshape(-1)

    loader = build_loader(train_scaled, args.lookback, args.batch_size, args.rollout_horizon)
    cfg = ModelConfig(
        model=args.model,
        lookback=args.lookback,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        nbeats_blocks=args.nbeats_blocks,
        nbeats_width=args.nbeats_width,
        nbeats_depth=args.nbeats_depth,
    )
    model = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.MSELoss()

    best_mae = float("inf")
    best_metrics: dict[str, float] = {"mae": float("inf"), "mse": float("inf")}
    patience_left = args.patience

    out_model_dir = Path(args.model_dir)
    out_model_dir.mkdir(parents=True, exist_ok=True)
    out_data_dir = Path(args.data_dir)
    out_data_dir.mkdir(parents=True, exist_ok=True)
    out_runs_dir = Path(args.results_dir) / "runs"
    out_runs_dir.mkdir(parents=True, exist_ok=True)

    scaler_path = out_data_dir / f"scaler_{args.model}_L{args.lookback}_seed{args.seed}.joblib"
    save_scaler(scaler, scaler_path)

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses = []
        p_sched = min(args.scheduled_sampling_max, (epoch / max(args.epochs, 1)) * args.scheduled_sampling_max)
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device).float()
            y_batch = y_batch.to(device).float()

            if args.noise_std > 0:
                x_batch = x_batch + torch.randn_like(x_batch) * args.noise_std

            pred = model(x_batch)
            one_step_loss = criterion(pred, y_batch[:, 0])

            if args.rollout_horizon > 1:
                aux_loss = scheduled_sampling_rollout_loss(model, x_batch, y_batch, p_sched)
                loss = one_step_loss + args.aux_rollout_weight * aux_loss
            else:
                aux_loss = torch.tensor(0.0, device=device)
                loss = one_step_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        holdout_pred_scaled = recursive_forecast_scaled(model, train_scaled, args.holdout_size, args.lookback, device=device)
        holdout_pred = scaler.inverse_transform(holdout_pred_scaled).reshape(-1)
        holdout_true = split.holdout.reshape(-1)
        metrics = compute_metrics(holdout_pred, holdout_true)

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(epoch_losses)) if epoch_losses else 0.0,
            "one_step_aux_note": float(args.aux_rollout_weight),
            "scheduled_sampling_prob": float(p_sched),
            "holdout_mae": metrics["mae"],
            "holdout_mse": metrics["mse"],
        }
        history.append(row)

        if metrics["mae"] < best_mae:
            best_mae = metrics["mae"]
            best_metrics = metrics
            patience_left = args.patience
            ckpt_path = out_model_dir / f"best_{args.model}_L{args.lookback}_seed{args.seed}.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": cfg.__dict__,
                    "scaler_path": scaler_path.as_posix(),
                    "best_metrics": best_metrics,
                },
                ckpt_path,
            )
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    run_path = out_runs_dir / f"{args.model}_L{args.lookback}_seed{args.seed}.json"
    run_path.write_text(json.dumps({"args": vars(args), "history": history, "best_metrics": best_metrics}, indent=2))
    return best_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one-step model with recursive-aware validation.")
    parser.add_argument("--xtrain", type=str, default="Xtrain.mat")
    parser.add_argument("--model", type=str, default="tcn", choices=["mlp", "lstm", "gru", "tcn", "nbeats"])
    parser.add_argument("--lookback", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--noise_std", type=float, default=0.02)
    parser.add_argument("--scheduled_sampling_max", type=float, default=0.5)
    parser.add_argument("--rollout_horizon", type=int, default=8)
    parser.add_argument("--aux_rollout_weight", type=float, default=0.2)
    parser.add_argument("--hidden_size", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--nbeats_blocks", type=int, default=3)
    parser.add_argument("--nbeats_width", type=int, default=128)
    parser.add_argument("--nbeats_depth", type=int, default=4)
    parser.add_argument("--holdout_size", type=int, default=200)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--model_dir", type=str, default="models")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--results_dir", type=str, default="results")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    best = train(args)
    print(f"Best holdout metrics: MAE={best['mae']:.6f}, MSE={best['mse']:.6f}")
