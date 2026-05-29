import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
import optuna

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from eegnet import (
    EEGNet,
    MEGWindowDataset,
    load_index, split_subset,
    file_aware_train_val_split, train_one_epoch, evaluate, count_parameters,
)

PREPROCESSED_DIR = os.path.join(ROOT_DIR, 'preprocessed')
CHECKPOINT_DIR = os.path.join(ROOT_DIR, 'checkpoints')

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
TASK_NAMES = ['rest', 'motor', 'story_math', 'working_memory']

def run_training(
    train_df, val_df, test_dfs,
    *, n_samples, label='run',
    epochs=60, batch_size=64, lr=1e-3, weight_decay=1e-4,
    patience=15,
    time_shift_max_frac=0.0,
    gaussian_noise_sigma=0.0,
    channel_dropout_p=0.0,
    trial=None,  # <-- Añadido para interactuar con Optuna
):
    print(f'\n=== {label} ===')
    
    train_ds = MEGWindowDataset(
        train_df, n_samples=n_samples, augment=True,
        time_shift_max_frac=time_shift_max_frac,
        gaussian_noise_sigma=gaussian_noise_sigma,
        channel_dropout_p=channel_dropout_p,
    )

    val_ds   = MEGWindowDataset(val_df, n_samples=n_samples, augment=False)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

    model = EEGNet(n_channels=248, n_samples=n_samples, n_classes=4).to(DEVICE)

    opt  = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    crit = torch.nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_state = None
    bad = 0
    t0 = time.time()
    
    for epoch in range(1, epochs+1):
        tl, ta = train_one_epoch(model, train_dl, opt, crit, DEVICE)
        v = evaluate(model, val_dl, crit, DEVICE)
        
        if v['acc'] > best_val_acc:
            best_val_acc = v['acc']
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            
        if epoch % 5 == 0 or epoch == 1:
            print(f'  ep {epoch:3d}  train={tl:.4f}/{ta:.3f}  '
                  f'val={v["loss"]:.4f}/{v["acc"]:.3f}  best={best_val_acc:.3f}')
        
        # --- Reporte y Poda de Optuna ---
        if trial is not None:
            trial.report(v['acc'], epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()
                
        if bad >= patience:
            print(f'  early stop at epoch {epoch}')
            break
            
    print(f'  time: {time.time() - t0:.1f}s')

    # Si la prueba fue podada muy temprano, podría no tener best_state todavía
    if best_state is not None:
        model.load_state_dict(best_state)
        
    test_results = {}
    for split_name, df in test_dfs.items():
        ds = MEGWindowDataset(df, n_samples=n_samples, augment=False)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        m  = evaluate(model, dl, crit, DEVICE)
        test_results[split_name] = m
        print(f'  TEST {split_name:12s}  loss={m["loss"]:.4f}  acc={m["acc"]:.3f}')

    return {'test': test_results, 'best_val_acc': best_val_acc, 'model': model}

def main():
    torch.manual_seed(0)
    np.random.seed(0)
    print('Device:', DEVICE)

    index, cfg = load_index(PREPROCESSED_DIR)
    n_samples = cfg['window_samples']
    print(f'Total windows: {len(index):,}  window_samples={n_samples}')

    # --- Preparación de Datos: INTRA ---
    intra_train_full = split_subset(index, 'intra', 'train')
    intra_test       = split_subset(index, 'intra', 'test')
    intra_train, intra_val = file_aware_train_val_split(intra_train_full, val_fraction=0.2, seed=0)

    # --- Preparación de Datos: CROSS ---
    cross_train_full = split_subset(index, 'cross', 'train')
    cross_test_dfs   = {
        f'cross/{s}': split_subset(index, 'cross', s) for s in ['test1', 'test2', 'test3']
    }
    cross_train, cross_val = file_aware_train_val_split(cross_train_full, val_fraction=0.15, seed=0)

    # =====================================================================
    # 1. ESTUDIO OPTUNA: INTRA-SUBJECT
    # =====================================================================
    def intra_objective(trial):
        lr = trial.suggest_float('lr', 1e-4, 5e-3, log=True)
        weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-2, log=True)
        batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
        
        # Rangos de aumentación moderados para Intra
        time_shift = trial.suggest_float('time_shift_max_frac', 0.0, 0.2)
        noise = trial.suggest_float('gaussian_noise_sigma', 0.0, 0.1)
        ch_dropout = trial.suggest_float('channel_dropout_p', 0.0, 0.2)

        res = run_training(
            intra_train, intra_val, test_dfs={},  # No evaluamos test en la optimización
            n_samples=n_samples, label=f'Intra - Trial {trial.number}',
            epochs=35, batch_size=batch_size, lr=lr, weight_decay=weight_decay, patience=8,
            time_shift_max_frac=time_shift, gaussian_noise_sigma=noise, channel_dropout_p=ch_dropout,
            trial=trial
        )
        return res['best_val_acc']

    print('\n>>> Optuna: Buscando hiperparámetros para Intra-subject...')
    intra_study = optuna.create_study(direction='maximize', pruner=optuna.pruners.MedianPruner())
    intra_study.optimize(intra_objective, n_trials=15)  # Ajusta los trials según tu GPU
    print(f'Mejores parámetros Intra: {intra_study.best_params}')

    # =====================================================================
    # 2. ESTUDIO OPTUNA: CROSS-SUBJECT
    # =====================================================================
    def cross_objective(trial):
        lr = trial.suggest_float('lr', 1e-4, 5e-3, log=True)
        # Mayor regularización por defecto para mitigar el fuerte sobreajuste inter-sujeto
        weight_decay = trial.suggest_float('weight_decay', 1e-3, 1e-1, log=True)
        batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
        
        # Rangos de aumentación más agresivos para obligar a generalizar
        time_shift = trial.suggest_float('time_shift_max_frac', 0.1, 0.4)
        noise = trial.suggest_float('gaussian_noise_sigma', 0.05, 0.2)
        ch_dropout = trial.suggest_float('channel_dropout_p', 0.1, 0.4)

        res = run_training(
            cross_train, cross_val, test_dfs={}, 
            n_samples=n_samples, label=f'Cross - Trial {trial.number}',
            epochs=45, batch_size=batch_size, lr=lr, weight_decay=weight_decay, patience=7,
            time_shift_max_frac=time_shift, gaussian_noise_sigma=noise, channel_dropout_p=ch_dropout,
            trial=trial
        )
        return res['best_val_acc']

    print('\n>>> Optuna: Buscando hiperparámetros para Cross-subject...')
    cross_study = optuna.create_study(direction='maximize', pruner=optuna.pruners.MedianPruner())
    cross_study.optimize(cross_objective, n_trials=15)
    print(f'Mejores parámetros Cross: {cross_study.best_params}')

    # =====================================================================
    # 3. ENTRENAMIENTOS FINALES CON LOS MEJORES PARÁMETROS
    # =====================================================================
    print('\n==================================================')
    print('>>> EJECUTANDO ENTRENAMIENTOS FINALES')
    print('==================================================')

    # Entrenamiento definitivo Intra-subject
    intra_run = run_training(
        intra_train, intra_val,
        test_dfs={'intra/test': intra_test},
        n_samples=n_samples,
        label='EEGNet — Intra-subject (FINAL)',
        epochs=60, patience=15,
        **intra_study.best_params  # Aplica automáticamente los mejores valores encontrados
    )

    # Entrenamiento definitivo Cross-subject
    cross_run = run_training(
        cross_train, cross_val,
        test_dfs=cross_test_dfs,
        n_samples=n_samples,
        label='EEGNet — Cross-subject (FINAL)',
        epochs=80, patience=20,
        **cross_study.best_params  # Aplica automáticamente los mejores valores encontrados
    )

    # Reporte de resultados en Test (Tu bloque original)
    print('\n=== EEGNet — final results ===')
    all_results = [('intra/test', intra_run['test']['intra/test'])] + list(cross_run['test'].items())
    rows = []
    for name, m in all_results:
        rows.append({'split': name, 'accuracy': m['acc'], 'loss': m['loss']})
        print(f'\n[{name}]')
        print(classification_report(m['labels'], m['preds'],
                                    target_names=TASK_NAMES, digits=3, zero_division=0))
    print(pd.DataFrame(rows).to_string(index=False))

    cross_mean = np.mean([cross_run['test'][k]['acc'] for k in ['cross/test1', 'cross/test2', 'cross/test3']])
    print(f'\nMean cross-subject accuracy: {cross_mean:.3f}')
    print(f'Intra-subject accuracy:      {intra_run["test"]["intra/test"]["acc"]:.3f}')

    # Guardado de pesos (Tu bloque original)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    torch.save(intra_run['model'].state_dict(), os.path.join(CHECKPOINT_DIR, 'eegnet_intra.pt'))
    torch.save(cross_run['model'].state_dict(), os.path.join(CHECKPOINT_DIR, 'eegnet_cross.pt'))
    print(f'\nSaved checkpoints to {CHECKPOINT_DIR}/')

if __name__ == '__main__':
    main()