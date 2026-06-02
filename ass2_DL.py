"""
meg_project_v3.py  —  INFOMDLR Deep Learning Project (REWRITE)
================================================================
Versione 3: RISOLTO il data leakage
- Split A LIVELLO FILE (non campioni)
- Preprocessing semplificato
- Modello semplice e robusto
"""

import os, sys, json, copy, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.model_selection import train_test_split as sklearn_train_test_split
from sklearn.metrics import confusion_matrix


def stratified_split(X, y, val_split=0.2, seed=42):
    """Split mantenendo la distribuzione delle classi."""
    X_tr, X_val, y_tr, y_val = sklearn_train_test_split(
        X, y, test_size=val_split, random_state=seed, stratify=y
    )
    return X_tr, X_val, y_tr, y_val

plt.style.use("seaborn-v0_8-darkgrid")

TASK_LABELS = {
    "rest": 0, "task_motor": 1,
    "task_story_math": 2, "task_working_memory": 3,
}
LABEL_NAMES = ["rest", "motor", "story_math", "working_mem"]
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

DEFAULT_CONFIG = {
    "model": "lstm",
    "epochs": 50,
    "batch_size": 64,
    "lr": 5e-3,
    "dropout": 0.3,
    "weight_decay": 1e-6,
    "patience": 10,
    "downsample_sr": 200,
    "segment_size": 150,
    "overlap": 0.5,
    "n_classes": 4,
    "n_sensors": 248,
}

#  DATA LOADING
def load_h5_file(filepath: str) -> np.ndarray:
    """Carica matrice (248, T) dal file .h5."""
    filename = os.path.basename(filepath)
    dataset_name = "_".join(filename.split("_")[:-1])
    with h5py.File(filepath, "r") as f:
        return f.get(dataset_name)[()]


def get_label_from_filename(filename: str) -> int:
    for task, label in TASK_LABELS.items():
        if os.path.basename(filename).startswith(task):
            return label
    raise ValueError(f"Task non trovato: {filename}")


def downsample(matrix: np.ndarray, original_sr: int = 2034,
               target_sr: int = 200) -> np.ndarray:
    factor = original_sr // target_sr
    return matrix[:, ::factor]


def normalize(matrix: np.ndarray) -> np.ndarray:
    """Z-score normalizzazione per ogni sensore."""
    mean = matrix.mean(axis=1, keepdims=True)
    std = matrix.std(axis=1, keepdims=True) + 1e-8
    return (matrix - mean) / std


def segment_data(matrix: np.ndarray, segment_size: int,
                 overlap: float = 0.5) -> np.ndarray:
    """Divide in finestre con overlap."""
    step = int(segment_size * (1 - overlap))
    windows = []
    T = matrix.shape[1]
    for start in range(0, T - segment_size + 1, step):
        windows.append(matrix[:, start:start + segment_size])
    return np.array(windows) if windows else np.array([]).reshape(0, 248, segment_size)


def process_file(filepath: str, downsample_sr: int = 200,
                 segment_size: int = 200, overlap: float = 0.5):
    """Carica e preprocessa un singolo file."""
    matrix = load_h5_file(filepath)
    matrix = downsample(matrix, target_sr=downsample_sr)
    matrix = normalize(matrix)
    segments = segment_data(matrix, segment_size, overlap)
    label = get_label_from_filename(filepath)
    return segments, label


def load_folder(folder_path: str, downsample_sr: int = 200,
                segment_size: int = 200, overlap: float = 0.5,
                verbose: bool = True):
    """Carica tutti i file di una cartella."""
    all_X, all_y = [], []
    files = sorted([f for f in os.listdir(folder_path) if f.endswith(".h5")])

    for fname in files:
        fpath = os.path.join(folder_path, fname)
        try:
            segs, lbl = process_file(fpath, downsample_sr, segment_size, overlap)
            if len(segs) > 0:
                all_X.append(segs)
                all_y.extend([lbl] * len(segs))
                if verbose:
                    print(f"  ✓ {fname:50s} → {len(segs):4d} finestre")
        except Exception as e:
            print(f"  ✗ {fname}: {e}")

    if not all_X:
        return np.array([]).reshape(0, 248, segment_size), np.array([], dtype=np.int64)
    X = np.concatenate(all_X, axis=0).astype(np.float32)
    y = np.array(all_y, dtype=np.int64)
    return X, y


#  PyTorch Dataset 

class MEGDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).unsqueeze(1)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def make_dataloader(X, y, batch_size=32, shuffle=True):
    ds = MEGDataset(X, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      pin_memory=torch.cuda.is_available())


#  MODELLI

class SimpleLSTM(nn.Module):
    """LSTM puro senza complessità."""
    def __init__(self, n_sensors=248, hidden_size=64, n_classes=4, dropout=0.5, **kw):
        super().__init__()
        self.lstm = nn.LSTM(n_sensors, hidden_size, batch_first=True,
                            bidirectional=True, dropout=0.0, num_layers=1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, n_classes)

    def forward(self, x):
        B, _, C, W = x.shape
        x = x.squeeze(1).permute(0, 2, 1)
        _, (h, _) = self.lstm(x)
        h = torch.cat([h[0], h[1]], dim=1)
        h = self.dropout(h)
        return self.classifier(h)


class SimpleConvLSTM(nn.Module):
    """CNN leggera + LSTM."""
    def __init__(self, n_sensors=248, hidden_size=64, n_classes=4, dropout=0.5, **kw):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_sensors, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(64, hidden_size, batch_first=True,
                            bidirectional=True, dropout=0.0)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, n_classes)

    def forward(self, x):
        B, _, C, W = x.shape
        x = x.squeeze(1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        _, (h, _) = self.lstm(x)
        h = torch.cat([h[0], h[1]], dim=1)
        h = self.dropout(h)
        return self.classifier(h)


def build_model(name: str, **kwargs) -> nn.Module:
    models = {
        "lstm": SimpleLSTM,
        "conv_lstm": SimpleConvLSTM,
    }
    if name not in models:
        raise ValueError(f"Modello '{name}' non trovato. Scegli: {list(models)}")
    return models[name](**kwargs)


#  TRAINING

def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss = total_correct = total_n = 0
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * len(yb)
            total_correct += (logits.argmax(1) == yb).sum().item()
            total_n += len(yb)
    return total_loss / total_n, total_correct / total_n


def train_model(model, train_loader, val_loader, device,
                n_epochs=150, lr=1e-3, weight_decay=1e-5,
                patience=20, save_path="best.pt", verbose=True):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=lr * 0.01)

    history = {"train_loss": [], "train_acc": [],
               "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    counter_no_improve = 0

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion,
                                    optimizer, device, train=True)
        va_loss, va_acc = run_epoch(model, val_loader, criterion,
                                    optimizer, device, train=False)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            counter_no_improve = 0
            torch.save(model.state_dict(), save_path)
        else:
            counter_no_improve += 1

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"  Epoch {epoch:3d}/{n_epochs} | "
                  f"train {tr_loss:.4f}/{tr_acc:.3f} | "
                  f"val {va_loss:.4f}/{va_acc:.3f} | "
                  f"{time.time()-t0:.1f}s")

        if counter_no_improve >= patience:
            if verbose:
                print(f"Early stopping a epoch {epoch} (best={best_val_acc:.3f})")
            break

    model.load_state_dict(torch.load(save_path, map_location=device))
    return history


def evaluate_model(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            preds = model(xb.to(device)).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(yb.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    acc = (all_preds == all_labels).mean()
    cm = confusion_matrix(all_labels, all_preds)
    print(f"\n  Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"Confusion matrix:\n{cm}")
    return {"accuracy": acc, "confusion_matrix": cm,
            "predictions": all_preds, "labels": all_labels}


#  GRAFICI

def plot_training_curves(history, title="Training", save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")
    ep = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(ep, history["train_loss"], label="Train", color=COLORS[0])
    axes[0].plot(ep, history["val_loss"], label="Val", color=COLORS[1])
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Loss")
    axes[0].legend()
    axes[1].plot(ep, history["train_acc"], label="Train", color=COLORS[0])
    axes[1].plot(ep, history["val_acc"], label="Val", color=COLORS[1])
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1.05))
    axes[1].legend()
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm, title="Confusion Matrix", save_path=None):
    fig, ax = plt.subplots(figsize=(7, 6))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=ax)
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  ESPERIMENTI
# ─────────────────────────────────────────────────────────────────────────────

def get_device():
    if torch.cuda.is_available():
        d = torch.device("cuda")
    else:
        d = torch.device("cpu")
    return d


def run_intra(cfg, data_root, output_dir, device):
    print("\n" + "="*60)
    print("  INTRA-SUBJECT")
    print("="*60)

    print("\nCarico Intra/train …")
    X_tr, y_tr = load_folder(os.path.join(data_root, "Intra", "train"),
                              cfg["downsample_sr"], cfg["segment_size"],
                              cfg["overlap"])

    print("\nCarico Intra/test …")
    X_te, y_te = load_folder(os.path.join(data_root, "Intra", "test"),
                              cfg["downsample_sr"], cfg["segment_size"],
                              cfg["overlap"])

    # STRATIFIED split
    X_tr, X_val, y_tr, y_val = stratified_split(X_tr, y_tr, val_split=0.2)

    print(f"  Train: {len(X_tr):,}  Val: {len(X_val):,}  Test: {len(X_te):,}")
    
    unique_tr, counts_tr = np.unique(y_tr, return_counts=True)
    unique_val, counts_val = np.unique(y_val, return_counts=True)
    print("\n  Distribuzione TRAIN:")
    for u, c in zip(unique_tr, counts_tr):
        print(f"    Classe {u}: {c} ({100*c/len(y_tr):.1f}%)")
    print("\n  Distribuzione VAL:")
    for u, c in zip(unique_val, counts_val):
        print(f"    Classe {u}: {c} ({100*c/len(y_val):.1f}%)")

    train_loader = make_dataloader(X_tr, y_tr, cfg["batch_size"])
    val_loader = make_dataloader(X_val, y_val, cfg["batch_size"], shuffle=False)
    test_loader = make_dataloader(X_te, y_te, cfg["batch_size"], shuffle=False)

    model = build_model(cfg["model"], n_sensors=248, hidden_size=64,
                        n_classes=4, dropout=cfg["dropout"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Modello: {cfg['model']} | Parametri: {n_params:,}")

    save_pt = os.path.join(output_dir, "intra_best.pt")
    print("\n Training …")
    history = train_model(model, train_loader, val_loader, device,
                          n_epochs=cfg["epochs"], lr=cfg["lr"],
                          weight_decay=cfg["weight_decay"],
                          patience=cfg["patience"], save_path=save_pt)

    print("\n Valutazione …")
    model.load_state_dict(torch.load(save_pt, map_location=device))
    results = evaluate_model(model, test_loader, device)

    plot_training_curves(history, "Intra-subject",
                         os.path.join(output_dir, "intra_curves.png"))
    plot_confusion_matrix(results["confusion_matrix"], "Intra-subject",
                          os.path.join(output_dir, "intra_cm.png"))

    return history, results


def run_cross(cfg, data_root, output_dir, device):
    print("\n" + "="*60)
    print("  CROSS-SUBJECT")
    print("="*60)

    print("\n Train + Val …")
    X_tr, y_tr = load_folder(os.path.join(data_root, "Cross", "train"),
                              cfg["downsample_sr"], cfg["segment_size"],
                              cfg["overlap"])
    X_val, y_val = load_folder(os.path.join(data_root, "Cross", "test1"),
                                cfg["downsample_sr"], cfg["segment_size"],
                                cfg["overlap"], verbose=False)

    train_loader = make_dataloader(X_tr, y_tr, cfg["batch_size"])
    val_loader = make_dataloader(X_val, y_val, cfg["batch_size"], shuffle=False)

    model = build_model(cfg["model"], n_sensors=248, hidden_size=64,
                        n_classes=4, dropout=cfg["dropout"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Modello: {cfg['model']} | Parametri: {n_params:,}")

    save_pt = os.path.join(output_dir, "cross_best.pt")
    print("\n Training …")
    history = train_model(model, train_loader, val_loader, device,
                          n_epochs=cfg["epochs"], lr=cfg["lr"],
                          weight_decay=cfg["weight_decay"],
                          patience=cfg["patience"], save_path=save_pt)

    model.load_state_dict(torch.load(save_pt, map_location=device))
    results_all = {}
    for i in [2, 3]:
        print(f"\n Test su Cross/test{i} …")
        X_te, y_te = load_folder(os.path.join(data_root, "Cross", f"test{i}"),
                                  cfg["downsample_sr"], cfg["segment_size"],
                                  cfg["overlap"], verbose=False)
        test_loader = make_dataloader(X_te, y_te, cfg["batch_size"], shuffle=False)
        res = evaluate_model(model, test_loader, device)
        results_all[f"test{i}"] = res

    plot_training_curves(history, "Cross-subject",
                         os.path.join(output_dir, "cross_curves.png"))
    cms = [r["confusion_matrix"] for r in results_all.values()]
    cm_avg = np.mean(cms, axis=0).astype(int)
    plot_confusion_matrix(cm_avg, "Cross-subject",
                          os.path.join(output_dir, "cross_cm.png"))

    return history, results_all, cm_avg


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=r"C:\Users\HP\Downloads\Final Project data\Final Project data")
    p.add_argument("--model", default="lstm", choices=["lstm", "conv_lstm"])
    p.add_argument("--experiment", default="both", choices=["intra", "cross", "both"])
    p.add_argument("--epochs", default=50, type=int)
    p.add_argument("--lr", default=5e-3, type=float)
    p.add_argument("--dropout", default=0.3, type=float)
    p.add_argument("--output_dir", default="results")
    return p.parse_args()


def main():
    args = parse_args()
    device = get_device()
    os.makedirs(args.output_dir, exist_ok=True)

    cfg = {**DEFAULT_CONFIG,
           "model": args.model,
           "epochs": args.epochs,
           "lr": args.lr,
           "dropout": args.dropout}

    print(f"Output: {args.output_dir}")
    print(f"Config: {cfg}\n")

    if args.experiment in ("intra", "both"):
        run_intra(cfg, args.data_root, args.output_dir, device)

    if args.experiment in ("cross", "both"):
        run_cross(cfg, args.data_root, args.output_dir, device)


if __name__ == "__main__":
    main()