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
    """"Split keeping class distributions consistent."""
    X_tr, X_val, y_tr, y_val = sklearn_train_test_split(
        X, y, test_size=val_split, random_state=seed, stratify=y
    )
    return X_tr, X_val, y_tr, y_val


TASK_LABELS = {
    "rest": 0, "task_motor": 1,
    "task_story_math": 2, "task_working_memory": 3,
}
LABEL_NAMES = ["rest", "motor", "story_math", "working_mem"]
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

DEFAULT_CONFIG = {
    "model": "cascade",
    "epochs": 100,
    "batch_size": 64,
    "lr": 1e-3,
    "dropout": 0.4,
    "weight_decay": 1e-5,
    "patience": 15,
    "downsample_sr": 200,
    "segment_size": 150,
    "overlap": 0.5,
    "n_classes": 4,
    "n_sensors": 248,
}

#DATA LOADING

def load_h5_file(filepath: str) -> np.ndarray:
    filename = os.path.basename(filepath)
    dataset_name = "_".join(filename.split("_")[:-1])
    with h5py.File(filepath, "r") as f:
        return f.get(dataset_name)[()]


def get_label_from_filename(filename: str) -> int:
    for task, label in TASK_LABELS.items():
        if os.path.basename(filename).startswith(task):
            return label
    raise ValueError(f"Task not found: {filename}")


def downsample(matrix: np.ndarray, original_sr: int = 2034,
               target_sr: int = 200) -> np.ndarray:
    factor = original_sr // target_sr
    return matrix[:, ::factor]


def normalize(matrix: np.ndarray) -> np.ndarray:
    mean = matrix.mean(axis=1, keepdims=True)
    std = matrix.std(axis=1, keepdims=True) + 1e-8
    return (matrix - mean) / std


def segment_data(matrix: np.ndarray, segment_size: int,
                 overlap: float = 0.5) -> np.ndarray:
    step = int(segment_size * (1 - overlap))
    windows = []
    T = matrix.shape[1]
    for start in range(0, T - segment_size + 1, step):
        windows.append(matrix[:, start:start + segment_size])
    return np.array(windows) if windows else np.array([]).reshape(0, 248, segment_size)


def process_file(filepath: str, downsample_sr: int = 200,
                 segment_size: int = 200, overlap: float = 0.5):
    matrix = load_h5_file(filepath)
    matrix = downsample(matrix, target_sr=downsample_sr)
    matrix = normalize(matrix)
    segments = segment_data(matrix, segment_size, overlap)
    label = get_label_from_filename(filepath)
    return segments, label


def load_folder(folder_path: str, downsample_sr: int = 200,
                segment_size: int = 200, overlap: float = 0.5,
                verbose: bool = True):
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


# MEG DATASET E DATALOADER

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


#MODELS

#Self Attention to model long-range dependencies in the temporal dimension after CNN feature extraction
class SelfAttentionBlock(nn.Module):
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        return self.norm(x + attn_out)

#Global Attention to aggregate BiLSTM outputs into a fixed-size context vector, allowing the model to focus on the most relevant time steps for classification
class GlobalAttention(nn.Module):
    """
    Bahdanau-style Global Attention
    """

    def __init__(self, hidden_dim):
        super().__init__()

        self.W = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, lstm_out):
        # lstm_out -> (B,T,H)

        scores = self.v(
            torch.tanh(
                self.W(lstm_out)
            )
        ).squeeze(-1)

        weights = torch.softmax(scores, dim=1)

        context = torch.sum(
            lstm_out * weights.unsqueeze(-1),
            dim=1
        )

        return context, weights

#CascadeNet to combine CNN for spatial feature extraction, Self Attention for temporal dependencies, BiLSTM for sequential modeling, and Global Attention for final classification
class CascadeNet(nn.Module):
    """
    CNN + Self Attention + BiLSTM + Global Attention

    Input:
        (B,1,248,T)

    Output:
        logits (B,n_classes)
    """

    def __init__(
        self,
        n_sensors=248,
        n_timesteps=150,
        n_classes=4,
        dropout=0.3,
        **kwargs
    ):
        super().__init__()

        self.cnn = nn.Sequential(

            nn.Conv2d(
                1,
                32,
                kernel_size=(n_sensors, 1),
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ELU(),

            nn.Conv2d(
                32,
                64,
                kernel_size=(1, 15),
                padding=(0, 7),
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),

            nn.Conv2d(
                64,
                128,
                kernel_size=(1, 9),
                padding=(0, 4),
                bias=False
            ),
            nn.BatchNorm2d(128),
            nn.ELU(),
            nn.AvgPool2d((1, 2)),
            nn.Dropout(dropout),
        )

        self.self_attention = SelfAttentionBlock(
            embed_dim=128,
            num_heads=4,
            dropout=dropout
        )

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )

        self.global_attention = GlobalAttention(
            hidden_dim=256
        )

        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Dropout(dropout),

            nn.Linear(
                128,
                n_classes
            )
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():

            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight,
                    nonlinearity="relu"
                )

            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):

        x = self.cnn(x)

        # (B,128,1,T')
        x = x.squeeze(2)

        # (B,T',128)
        x = x.permute(0, 2, 1)

        x = self.self_attention(x)

        lstm_out, _ = self.lstm(x)

        context, _ = self.global_attention(
            lstm_out
        )

        logits = self.classifier(context)

        return logits

def build_model(name: str, **kwargs) -> nn.Module:

    models = {
        "cascade": CascadeNet,
    }

    if name not in models:
        raise ValueError(
            f"Model '{name}' not found. "
            f"Choose from: {list(models)}"
        )

    return models[name](**kwargs)


# TRAINING

#epoch loop for training or evaluation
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

#training loop with early stopping and model checkpointing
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
                print(f" Early stopping at epoch {epoch} (best={best_val_acc:.3f})")
            break

    model.load_state_dict(torch.load(save_path, map_location=device))
    return history

#evaluation on test set with accuracy and confusion matrix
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

#PLOTTING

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



#UTILS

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
        print(f"    Class {u}: {c} ({100*c/len(y_tr):.1f}%)")
    print("\n  Distribuzione VAL:")
    for u, c in zip(unique_val, counts_val):
        print(f"    Class {u}: {c} ({100*c/len(y_val):.1f}%)")

    train_loader = make_dataloader(X_tr, y_tr, cfg["batch_size"])
    val_loader = make_dataloader(X_val, y_val, cfg["batch_size"], shuffle=False)
    test_loader = make_dataloader(X_te, y_te, cfg["batch_size"], shuffle=False)

    model = build_model(cfg["model"], n_sensors=248, n_timesteps=cfg["segment_size"],
                        n_classes=4, dropout=cfg["dropout"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Model: {cfg['model']} | Parameters: {n_params:,}")

    save_pt = os.path.join(output_dir, "intra_best.pt")
    print("\nTraining …")
    history = train_model(model, train_loader, val_loader, device,
                          n_epochs=cfg["epochs"], lr=cfg["lr"],
                          weight_decay=cfg["weight_decay"],
                          patience=cfg["patience"], save_path=save_pt)

    print("\nEvaluating …")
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

    print("\nLoad Cross/train …")
    X_tr, y_tr = load_folder(os.path.join(data_root, "Cross", "train"),
                              cfg["downsample_sr"], cfg["segment_size"],
                              cfg["overlap"])

    X_tr, X_val, y_tr, y_val = stratified_split(X_tr, y_tr, val_split=0.2)

    unique_tr, counts_tr = np.unique(y_tr, return_counts=True)
    unique_val, counts_val = np.unique(y_val, return_counts=True)
    print(f"\n  Train: {len(X_tr):,}  Val: {len(X_val):,}")
    print("\n  Distribuzione TRAIN:")
    for u, c in zip(unique_tr, counts_tr):
        print(f"    Class {u}: {c} ({100*c/len(y_tr):.1f}%)")
    print("\n  Distribuzione VAL:")
    for u, c in zip(unique_val, counts_val):
        print(f"    Class {u}: {c} ({100*c/len(y_val):.1f}%)")

    train_loader = make_dataloader(X_tr, y_tr, cfg["batch_size"])
    val_loader = make_dataloader(X_val, y_val, cfg["batch_size"], shuffle=False)

    model = build_model(cfg["model"], n_sensors=248, n_timesteps=cfg["segment_size"],
                        n_classes=4, dropout=cfg["dropout"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Model: {cfg['model']} | Parameters: {n_params:,}")

    save_pt = os.path.join(output_dir, "cross_best.pt")
    print("\nTraining …")
    history = train_model(model, train_loader, val_loader, device,
                          n_epochs=cfg["epochs"], lr=cfg["lr"],
                          weight_decay=cfg["weight_decay"],
                          patience=cfg["patience"], save_path=save_pt)

    model.load_state_dict(torch.load(save_pt, map_location=device))
    results_all = {}
    for i in [1, 2, 3]:
        print(f"\nTest on Cross/test{i} …")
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
    plot_confusion_matrix(cm_avg, "Cross-subject (media test1+2+3)",
                          os.path.join(output_dir, "cross_cm.png"))

    return history, results_all, cm_avg


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=r"C:\Users\HP\Downloads\Final Project data\Final Project data")
    p.add_argument("--model", default="cascade", choices=["cnn", "cascade"])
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