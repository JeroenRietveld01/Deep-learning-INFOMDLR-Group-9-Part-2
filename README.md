# Deep Learning Assignment - Santa Fe Laser Forecasting

This project implements a reproducible deep-learning pipeline for one-step-ahead
training and 200-step recursive forecasting on the Santa Fe laser time series.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Project structure

- `src/data.py` - data loading, scaling, and window generation.
- `src/models.py` - forecasting architectures (MLP/LSTM/GRU/TCN/N-BEATS-lite).
- `src/train.py` - training with optional noise injection and scheduled sampling.
- `src/tune.py` - Optuna hyperparameter search including lookback tuning.
- `src/recursive_predict.py` - recursive rollout and ensemble prediction.
- `src/evaluate.py` - MAE/MSE computation and plots against `Xtest.mat`.
- `paper/main.tex` - IEEE two-column report template.

## Typical workflow

```bash
# 1) Train a model
python -m src.train --model tcn --lookback 20 --epochs 300

# 2) Tune hyperparameters
python -m src.tune --model tcn --trials 40

# 3) Generate recursive holdout forecasts
python -m src.recursive_predict --checkpoint models/best_tcn.pt --steps 200

# 4) Evaluate when Xtest.mat is available
python -m src.evaluate --checkpoint models/best_tcn.pt --xtest Xtest.mat
```

## Notes

- `Xtrain.mat` is required and expected in the project root.
- On May 8, place `Xtest.mat` in the project root before running `src.evaluate`.
