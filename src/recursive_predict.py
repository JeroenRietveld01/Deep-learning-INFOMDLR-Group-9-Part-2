from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

cache_root = Path(".cache").resolve()
cache_root.mkdir(parents=True, exist_ok=True)
mpl_cache = Path(".mplconfig").resolve()
mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", cache_root.as_posix())
os.environ.setdefault("MPLCONFIGDIR", mpl_cache.as_posix())

import numpy as np
import torch

from .data import load_scaler, load_xtrain, recursive_holdout_split
from .models import ModelConfig, build_model


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ModelConfig(**ckpt["model_config"])
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def recursive_forecast_scaled(model: torch.nn.Module, history_scaled: np.ndarray, steps: int, lookback: int, device: torch.device) -> np.ndarray:
    window = history_scaled[-lookback:].astype(np.float32).copy()
    preds: list[float] = []
    with torch.no_grad():
        for _ in range(steps):
            x = torch.from_numpy(window[-lookback:]).to(device).view(1, lookback)
            y = model(x).item()
            preds.append(float(y))
            window = np.append(window, y).astype(np.float32)
    return np.asarray(preds, dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate recursive forecasts from one or many checkpoints.")
    parser.add_argument("--checkpoint", type=str, default="", help="Path to single checkpoint.")
    parser.add_argument("--checkpoint_glob", type=str, default="", help="Glob for ensembling, e.g. models/best_tcn*.pt")
    parser.add_argument("--xtrain", type=str, default="Xtrain.mat")
    parser.add_argument("--holdout_size", type=int, default=200)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--skip_plot", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    checkpoints: list[Path] = []
    if args.checkpoint:
        checkpoints.append(Path(args.checkpoint))
    if args.checkpoint_glob:
        checkpoints.extend(sorted(Path(".").glob(args.checkpoint_glob)))
    checkpoints = sorted(set(checkpoints))
    if not checkpoints:
        raise ValueError("Provide --checkpoint or --checkpoint_glob.")

    series = load_xtrain(args.xtrain)
    split = recursive_holdout_split(series, holdout_size=args.holdout_size)

    preds_denorm = []
    model_infos = []
    for ckpt_path in checkpoints:
        model, ckpt = load_model(ckpt_path, device)
        scaler = load_scaler(ckpt["scaler_path"])
        train_scaled = scaler.transform(split.train).reshape(-1)
        pred_scaled = recursive_forecast_scaled(
            model=model,
            history_scaled=train_scaled,
            steps=args.steps,
            lookback=int(ckpt["model_config"]["lookback"]),
            device=device,
        )
        pred = scaler.inverse_transform(pred_scaled).reshape(-1)
        preds_denorm.append(pred)
        model_infos.append({"checkpoint": ckpt_path.as_posix(), "metrics": ckpt.get("best_metrics", {})})

    preds_arr = np.stack(preds_denorm, axis=0)
    ensemble_pred = preds_arr.mean(axis=0)
    true_vals = split.holdout[: args.steps]
    mae = float(np.mean(np.abs(ensemble_pred - true_vals)))
    mse = float(np.mean((ensemble_pred - true_vals) ** 2))

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "predictions.npy", ensemble_pred.astype(np.float32))
    (out_dir / "ensemble_report.json").write_text(
        json.dumps(
            {
                "num_models": len(checkpoints),
                "checkpoints": model_infos,
                "holdout_mae": mae,
                "holdout_mse": mse,
            },
            indent=2,
        )
    )

    fig_path = out_dir / "plot_pred_vs_real.pdf"
    if not args.skip_plot:
        try:
            import matplotlib.pyplot as plt

            plt.figure(figsize=(8, 3))
            plt.plot(true_vals, label="real")
            plt.plot(ensemble_pred, label="pred")
            plt.title("Recursive 200-step holdout forecast")
            plt.xlabel("Step")
            plt.ylabel("Laser intensity")
            plt.legend()
            plt.tight_layout()
            plt.savefig(fig_path)
            plt.close()
        except Exception as exc:
            print(f"Plot generation skipped due to matplotlib issue: {exc}")
    print(f"Saved predictions with MAE={mae:.6f}, MSE={mse:.6f}")


if __name__ == "__main__":
    main()
