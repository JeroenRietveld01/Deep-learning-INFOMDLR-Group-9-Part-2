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
import scipy.io as sio
import torch

from .data import load_scaler, load_xtrain
from .models import ModelConfig, build_model
from .recursive_predict import recursive_forecast_scaled


def load_any_test_series(path: str | Path) -> np.ndarray:
    data = sio.loadmat(Path(path).as_posix())
    keys = [k for k in data.keys() if not k.startswith("__")]
    preferred = ["Xtest", "xtest", "XTest", "test", "X"]
    for k in preferred:
        if k in data:
            return np.asarray(data[k]).reshape(-1).astype(np.float32)
    if not keys:
        raise ValueError(f"No valid arrays found in {path}")
    return np.asarray(data[keys[0]]).reshape(-1).astype(np.float32)


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ModelConfig(**ckpt["model_config"])
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Final evaluation on released Xtest.mat.")
    parser.add_argument("--checkpoint", type=str, default="", help="Path to single checkpoint")
    parser.add_argument("--checkpoint_glob", type=str, default="", help="Glob for checkpoint ensemble")
    parser.add_argument("--xtrain", type=str, default="Xtrain.mat")
    parser.add_argument("--xtest", type=str, default="Xtest.mat")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--paper_figures_dir", type=str, default="paper/figures")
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

    train_series = load_xtrain(args.xtrain)
    test_series = load_any_test_series(args.xtest)
    steps = len(test_series)

    preds_denorm = []
    for ckpt_path in checkpoints:
        model, ckpt = load_model(ckpt_path, device)
        scaler = load_scaler(ckpt["scaler_path"])
        train_scaled = scaler.transform(train_series).reshape(-1)
        pred_scaled = recursive_forecast_scaled(
            model=model,
            history_scaled=train_scaled,
            steps=steps,
            lookback=int(ckpt["model_config"]["lookback"]),
            device=device,
        )
        pred = scaler.inverse_transform(pred_scaled).reshape(-1)
        preds_denorm.append(pred)

    ensemble_pred = np.mean(np.stack(preds_denorm, axis=0), axis=0)
    mae = float(np.mean(np.abs(ensemble_pred - test_series)))
    mse = float(np.mean((ensemble_pred - test_series) ** 2))

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "mae": mae,
                "mse": mse,
                "num_models": len(checkpoints),
                "steps": int(steps),
                "xtest": Path(args.xtest).as_posix(),
            },
            indent=2,
        )
    )

    np.save(out_dir / "predictions.npy", ensemble_pred.astype(np.float32))
    fig_path = out_dir / "plot_pred_vs_real.pdf"
    if not args.skip_plot:
        try:
            import matplotlib.pyplot as plt

            plt.figure(figsize=(8, 3))
            plt.plot(test_series, label="real")
            plt.plot(ensemble_pred, label="pred")
            plt.title("Prediction vs real on released test set")
            plt.xlabel("Step")
            plt.ylabel("Laser intensity")
            plt.legend()
            plt.tight_layout()
            plt.savefig(fig_path)
            plt.close()

            paper_dir = Path(args.paper_figures_dir)
            paper_dir.mkdir(parents=True, exist_ok=True)
            paper_fig_path = paper_dir / "pred_vs_real.pdf"
            paper_fig_path.write_bytes(fig_path.read_bytes())
        except Exception as exc:
            print(f"Plot generation skipped due to matplotlib issue: {exc}")

    print(f"MAE={mae:.6f}, MSE={mse:.6f}")
    print(f"Saved metrics: {metrics_path}")
    if not args.skip_plot:
        print(f"Saved plot: {fig_path}")


if __name__ == "__main__":
    main()
