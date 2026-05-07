from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import optuna

from .train import parse_args as parse_train_args
from .train import train


LOOKBACK_GRID = [5, 10, 15, 20, 25, 30, 40, 50]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optuna tuning for lookback and model hyperparameters.")
    parser.add_argument("--model", type=str, default="tcn", choices=["mlp", "lstm", "gru", "tcn", "nbeats"])
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--seeds", type=int, default=3, help="Number of seeds per trial.")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--xtrain", type=str, default="Xtrain.mat")
    parser.add_argument("--holdout_size", type=int, default=200)
    parser.add_argument("--study_name", type=str, default="santa_fe_tuning")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--model_dir", type=str, default="models")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--n_jobs", type=int, default=1)
    return parser.parse_args()


def build_train_namespace(base: argparse.Namespace) -> argparse.Namespace:
    train_ns = parse_train_args()
    for k, v in vars(base).items():
        if hasattr(train_ns, k):
            setattr(train_ns, k, v)
    return train_ns


def objective(trial: optuna.Trial, args: argparse.Namespace) -> float:
    lookback = trial.suggest_categorical("lookback", LOOKBACK_GRID)
    hidden_size = trial.suggest_categorical("hidden_size", [32, 64, 96, 128])
    dropout = trial.suggest_float("dropout", 0.0, 0.35)
    lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 5e-3, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
    rollout_horizon = trial.suggest_categorical("rollout_horizon", [5, 8, 10])
    aux_rollout_weight = trial.suggest_float("aux_rollout_weight", 0.0, 0.4)
    noise_std = trial.suggest_float("noise_std", 0.0, 0.05)

    num_layers = 1
    if args.model in {"lstm", "gru"}:
        num_layers = trial.suggest_int("num_layers", 1, 2)

    nbeats_blocks = 3
    nbeats_width = 128
    nbeats_depth = 4
    if args.model == "nbeats":
        nbeats_blocks = trial.suggest_int("nbeats_blocks", 2, 5)
        nbeats_width = trial.suggest_categorical("nbeats_width", [64, 128, 256])
        nbeats_depth = trial.suggest_int("nbeats_depth", 2, 5)

    maes = []
    mses = []
    for seed in range(args.seeds):
        cfg = argparse.Namespace(
            xtrain=args.xtrain,
            model=args.model,
            lookback=lookback,
            epochs=args.epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            dropout=dropout,
            noise_std=noise_std,
            scheduled_sampling_max=0.5,
            rollout_horizon=rollout_horizon,
            aux_rollout_weight=aux_rollout_weight,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nbeats_blocks=nbeats_blocks,
            nbeats_width=nbeats_width,
            nbeats_depth=nbeats_depth,
            holdout_size=args.holdout_size,
            patience=30,
            seed=1000 + seed,
            cpu=False,
            model_dir=args.model_dir,
            data_dir=args.data_dir,
            results_dir=args.results_dir,
        )
        best = train(cfg)
        maes.append(best["mae"])
        mses.append(best["mse"])

    trial.set_user_attr("mean_mse", float(np.mean(mses)))
    return float(np.mean(maes))


def main() -> None:
    args = parse_args()
    study = optuna.create_study(direction="minimize", study_name=args.study_name)
    study.optimize(lambda t: objective(t, args), n_trials=args.trials, n_jobs=args.n_jobs)

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best = {
        "best_value_mae": study.best_value,
        "best_params": study.best_params,
        "best_trial_attrs": study.best_trial.user_attrs,
        "n_trials": len(study.trials),
        "model": args.model,
    }
    (out_dir / f"best_params_{args.model}.json").write_text(json.dumps(best, indent=2))

    trials_export = []
    for tr in study.trials:
        row = {
            "number": tr.number,
            "value_mae": tr.value,
            "state": str(tr.state),
            **tr.params,
            **{f"attr_{k}": v for k, v in tr.user_attrs.items()},
        }
        trials_export.append(row)
    (out_dir / f"trials_{args.model}.json").write_text(json.dumps(trials_export, indent=2))
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
