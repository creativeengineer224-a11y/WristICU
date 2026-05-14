"""
Wrist ICU — LSTM Training Pipeline
====================================
Trains a time-series LSTM classifier to estimate physiological
deterioration risk from wearable biosignal windows.

Input  : 30-timestep windows of 7 biosignals
Output : 4-class risk label (SAFE / WATCH / WARNING / CRITICAL)

Pipeline
--------
  1. Generate medically-inspired synthetic time-series data
  2. Fit and save normalization parameters  (scaler.json)
  3. Build bidirectional LSTM with attention pooling
  4. Train with early stopping + LR scheduling
  5. Evaluate on held-out test set
  6. Save best model                        (wristicu_lstm.pt)

Research prototype only — not a medical diagnosis.
All physiological patterns are synthetically generated for
educational and engineering demonstration purposes.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ══════════════════════════════════════════════════════════════════════════════
# Constants  (edit here or override via CLI flags)
# ══════════════════════════════════════════════════════════════════════════════

SEQ_LEN           = 30       # timesteps per window (~2.5 min at 1 sample / 5 s)
N_FEATURES        = 7
N_CLASSES         = 4
CLASS_NAMES       = ["SAFE", "WATCH", "WARNING", "CRITICAL"]
FEATURE_NAMES     = [
    "heart_rate_bpm",
    "hrv_rmssd_ms",
    "spo2_percent",
    "glucose_mg_dl",
    "respiratory_rate",
    "skin_temperature_c",
    "motion_level",
]

SAMPLES_PER_CLASS = 700
BATCH_SIZE        = 64
EPOCHS            = 60
LEARNING_RATE     = 1e-3
HIDDEN_SIZE       = 128
NUM_LAYERS        = 2
DROPOUT           = 0.30
WEIGHT_DECAY      = 1e-4
PATIENCE          = 12       # early-stopping patience (epochs)
SEED              = 42

_ROOT       = Path(__file__).resolve().parent.parent
OUTPUT_DIR  = _ROOT / "models"
MODEL_PATH  = OUTPUT_DIR / "wristicu_lstm.pt"
SCALER_PATH = OUTPUT_DIR / "scaler.json"


# ══════════════════════════════════════════════════════════════════════════════
# Reproducibility
# ══════════════════════════════════════════════════════════════════════════════

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


# ══════════════════════════════════════════════════════════════════════════════
# Synthetic Physiological Data Generation
# ══════════════════════════════════════════════════════════════════════════════

# Each profile defines:
#   base  — resting class mean for each feature
#   noise — per-feature standard deviation of random noise
#   trend — total drift over the full window (base → base+trend)
#   phi   — AR(1) autocorrelation coefficient (higher = smoother series)
#
# Features order: HR, HRV, SpO2, Glucose, RR, Temp, Motion

_PROFILES: Dict[int, Dict[str, object]] = {
    0: {   # ── SAFE ─────────────────────────────────────────────────────────
        "base":  np.array([72.0,  55.0, 98.5,  92.0, 15.0, 36.3, 0.06]),
        "noise": np.array([ 5.0,   6.0,  0.5,   7.0,  1.5,  0.2, 0.03]),
        "trend": np.array([ 0.0,   0.0,  0.0,   0.0,  0.0,  0.0, 0.0 ]),
        "phi":   0.82,
    },
    1: {   # ── WATCH ────────────────────────────────────────────────────────
        # Mild tachycardia + suppressed HRV + borderline glucose
        "base":  np.array([105.0, 29.0, 94.5,  68.0, 21.0, 37.2, 0.12]),
        "noise": np.array([  7.0,  4.5,  0.8,   5.0,  2.0,  0.3, 0.06]),
        "trend": np.array([  5.0, -3.0, -0.5,  -4.0,  1.5,  0.3, 0.0 ]),
        "phi":   0.80,
    },
    2: {   # ── WARNING ──────────────────────────────────────────────────────
        # Significant tachycardia + autonomic suppression + mild hypoxia
        "base":  np.array([132.0, 14.0, 91.5,  52.0, 25.0, 38.0, 0.18]),
        "noise": np.array([  9.0,  3.0,  1.0,   4.5,  2.5,  0.4, 0.08]),
        "trend": np.array([ 10.0, -4.0, -1.5,  -6.0,  3.0,  0.5, 0.0 ]),
        "phi":   0.77,
    },
    3: {   # ── CRITICAL ─────────────────────────────────────────────────────
        # Severe tachycardia + collapsed HRV + hypoxia + hypoglycemia
        "base":  np.array([156.0,  7.0, 84.0,  38.0, 29.0, 38.8, 0.22]),
        "noise": np.array([  7.0,  1.5,  1.2,   3.0,  2.0,  0.3, 0.10]),
        "trend": np.array([ 11.0, -1.5, -2.5,  -4.0,  4.0,  0.6, 0.0 ]),
        "phi":   0.74,
    },
}

# Physiological clipping bounds (hard physical limits)
_CLIP_BOUNDS = np.array([
    [25,   230],    # HR  (BPM)
    [0.1,  300],    # HRV (ms)
    [50,   100],    # SpO2 (%)
    [20,   600],    # Glucose (mg/dL)
    [4,    60 ],    # RR (/min)
    [20,   45 ],    # Temp (°C)
    [0,    2.0],    # Motion (g)
])


def generate_sequence(class_label: int, seq_len: int = SEQ_LEN) -> np.ndarray:
    """
    Generate one synthetic physiological time-series window.

    Uses an AR(1) process with a linearly drifting mean so that:
      - Signals are temporally correlated (realistic waveform)
      - Each class has a distinct physiological signature
      - Deteriorating classes show worsening trends over the window

    Returns
    -------
    np.ndarray of shape (seq_len, N_FEATURES)
    """
    p     = _PROFILES[class_label]
    base  = p["base"].copy()
    noise = p["noise"]
    trend = p["trend"]
    phi   = p["phi"]

    seq = np.zeros((seq_len, N_FEATURES))
    # t=0 — start near class baseline with small perturbation
    seq[0] = base + noise * np.random.randn(N_FEATURES) * 0.4

    for t in range(1, seq_len):
        t_frac   = t / (seq_len - 1)               # 0 → 1 over the window
        mu_t     = base + trend * t_frac            # drifting target mean
        eps      = noise * np.random.randn(N_FEATURES) * 0.35
        seq[t]   = phi * seq[t - 1] + (1 - phi) * mu_t + eps

    # Enforce physiological plausibility
    for f in range(N_FEATURES):
        seq[:, f] = np.clip(seq[:, f], _CLIP_BOUNDS[f, 0], _CLIP_BOUNDS[f, 1])

    return seq


def generate_dataset(
    samples_per_class: int = SAMPLES_PER_CLASS,
    seq_len: int = SEQ_LEN,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build the full dataset — balanced across all four risk classes.

    Returns
    -------
    X : (N, seq_len, N_FEATURES)  float64
    y : (N,)                       int64
    """
    sequences: List[np.ndarray] = []
    labels:    List[int]        = []

    for cls in range(N_CLASSES):
        for _ in range(samples_per_class):
            sequences.append(generate_sequence(cls, seq_len))
            labels.append(cls)

    X = np.stack(sequences).astype(np.float32)     # (N, T, F)
    y = np.array(labels,   dtype=np.int64)
    return X, y


# ══════════════════════════════════════════════════════════════════════════════
# Feature Normalization
# ══════════════════════════════════════════════════════════════════════════════

def fit_scaler(X_train: np.ndarray) -> Dict:
    """
    Compute per-feature mean and std from training windows.
    Fit on training data only — never on val/test.
    """
    flat  = X_train.reshape(-1, N_FEATURES)   # (N*T, F)
    mean  = flat.mean(axis=0)
    std   = flat.std(axis=0)
    std   = np.where(std < 1e-8, 1e-8, std)   # guard against zero

    return {
        "feature_names": FEATURE_NAMES,
        "mean":          mean.tolist(),
        "std":           std.tolist(),
    }


def apply_scaler(X: np.ndarray, scaler: Dict) -> np.ndarray:
    mean = np.array(scaler["mean"], dtype=np.float32)
    std  = np.array(scaler["std"],  dtype=np.float32)
    return ((X - mean) / std).astype(np.float32)


def save_scaler(scaler: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(scaler, fh, indent=2)


# ══════════════════════════════════════════════════════════════════════════════
# PyTorch Dataset
# ══════════════════════════════════════════════════════════════════════════════

class WristICUDataset(Dataset):
    """Thin wrapper around normalized numpy arrays."""

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = torch.from_numpy(X)            # (N, T, F)  float32
        self.y = torch.from_numpy(y)            # (N,)       int64

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


# ══════════════════════════════════════════════════════════════════════════════
# Model
# ══════════════════════════════════════════════════════════════════════════════

class WristICU_LSTM(nn.Module):
    """
    Bidirectional LSTM with temporal attention for risk classification.

    Architecture
    ------------
    Input  (batch, seq_len, n_features)
      └─ BiLSTM ×2 layers
           └─ Attention pooling   (soft-weights across timesteps)
                └─ MLP classifier → (batch, n_classes) logits

    Attention allows the model to focus on the most informative
    timesteps within each 30-step window, which is clinically
    meaningful — deterioration often concentrates near the end.
    """

    def __init__(
        self,
        input_size:  int   = N_FEATURES,
        hidden_size: int   = HIDDEN_SIZE,
        num_layers:  int   = NUM_LAYERS,
        num_classes: int   = N_CLASSES,
        dropout:     float = DROPOUT,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size

        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
            bidirectional = True,
        )

        lstm_out_dim = hidden_size * 2   # bidirectional doubles output

        # Additive attention: scores each timestep
        self.attention = nn.Sequential(
            nn.Linear(lstm_out_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        # Final risk classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_out_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        lstm_out, _ = self.lstm(x)                          # (B, T, H*2)

        # Soft attention over timesteps
        attn_scores  = self.attention(lstm_out)              # (B, T, 1)
        attn_weights = torch.softmax(attn_scores, dim=1)    # (B, T, 1)
        context      = (lstm_out * attn_weights).sum(dim=1) # (B, H*2)

        return self.classifier(context)                      # (B, C)


# ══════════════════════════════════════════════════════════════════════════════
# Training & Evaluation Loops
# ══════════════════════════════════════════════════════════════════════════════

def train_epoch(
    model:     nn.Module,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device:    torch.device,
) -> Tuple[float, float]:
    """One full pass over the training set. Returns (avg_loss, accuracy)."""
    model.train()
    total_loss = correct = total = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        loss.backward()

        # Gradient clipping prevents exploding gradients in LSTM
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)
        preds       = logits.argmax(dim=1)
        correct    += (preds == y_batch).sum().item()
        total      += X_batch.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def validate_epoch(
    model:     nn.Module,
    loader:    DataLoader,
    criterion: nn.Module,
    device:    torch.device,
) -> Tuple[float, float]:
    """Validation pass — no gradient updates. Returns (avg_loss, accuracy)."""
    model.eval()
    total_loss = correct = total = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        logits      = model(X_batch)
        loss        = criterion(logits, y_batch)
        total_loss += loss.item() * X_batch.size(0)
        preds       = logits.argmax(dim=1)
        correct    += (preds == y_batch).sum().item()
        total      += X_batch.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_test(
    model:  nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict:
    """
    Full test-set evaluation.
    Returns accuracy, precision, recall, F1, confusion matrix,
    and a per-class classification report.
    """
    model.eval()
    all_preds:  List[int] = []
    all_labels: List[int] = []

    for X_batch, y_batch in loader:
        logits = model(X_batch.to(device))
        preds  = logits.argmax(dim=1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(y_batch.tolist())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall":    recall_score(y_true, y_pred,    average="weighted", zero_division=0),
        "f1":        f1_score(y_true, y_pred,        average="weighted", zero_division=0),
        "conf_matrix":    confusion_matrix(y_true, y_pred),
        "class_report":   classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Display Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _bar(char: str = "=", width: int = 62) -> str:
    return char * width


def print_confusion_matrix(cm: np.ndarray) -> None:
    col_w = 10
    header = " " * 12 + "".join(f"{n:>{col_w}}" for n in CLASS_NAMES)
    print(header)
    print("  " + "-" * (10 + col_w * N_CLASSES))
    for i, row in enumerate(cm):
        cells = "".join(f"{v:>{col_w}}" for v in row)
        print(f"  {CLASS_NAMES[i]:>9} |{cells}")


def print_class_distribution(y: np.ndarray, title: str) -> None:
    counts = {c: int((y == i).sum()) for i, c in enumerate(CLASS_NAMES)}
    row = "  ".join(f"{c}: {n}" for c, n in counts.items())
    print(f"  {title}: {row}")


# ══════════════════════════════════════════════════════════════════════════════
# CLI Arguments
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Wrist ICU — LSTM training (research prototype only)"
    )
    p.add_argument("--epochs",   type=int,   default=EPOCHS,           help="Max training epochs")
    p.add_argument("--lr",       type=float, default=LEARNING_RATE,    help="Initial learning rate")
    p.add_argument("--batch",    type=int,   default=BATCH_SIZE,       help="Batch size")
    p.add_argument("--samples",  type=int,   default=SAMPLES_PER_CLASS,help="Samples per class")
    p.add_argument("--hidden",   type=int,   default=HIDDEN_SIZE,      help="LSTM hidden units")
    p.add_argument("--layers",   type=int,   default=NUM_LAYERS,       help="LSTM layers")
    p.add_argument("--dropout",  type=float, default=DROPOUT,          help="Dropout rate")
    p.add_argument("--patience", type=int,   default=PATIENCE,         help="Early stopping patience")
    p.add_argument("--seed",     type=int,   default=SEED,             help="Random seed")
    p.add_argument("--no-cuda",  action="store_true",                  help="Force CPU training")
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    use_cuda = torch.cuda.is_available() and not args.no_cuda
    device   = torch.device("cuda" if use_cuda else "cpu")

    # ── Header ────────────────────────────────────────────────────────────────
    print(_bar())
    print("  Wrist ICU — LSTM Training Pipeline")
    print("  Research prototype only — not a medical diagnosis.")
    print(_bar())
    print(f"  Device          : {device}")
    print(f"  Seed            : {args.seed}")
    print(f"  Samples / class : {args.samples}  ×  {N_CLASSES} classes  =  {args.samples * N_CLASSES} total")
    print(f"  Sequence length : {SEQ_LEN} timesteps  ×  {N_FEATURES} features")
    print(f"  Max epochs      : {args.epochs}  (early stopping patience = {args.patience})")
    print(f"  Architecture    : BiLSTM  hidden={args.hidden}  layers={args.layers}  dropout={args.dropout}")
    print(_bar())

    # ── [1] Generate synthetic data ───────────────────────────────────────────
    print("\n[1/6]  Generating synthetic physiological time-series data ...")
    t0 = time.time()
    X, y = generate_dataset(args.samples)
    print(f"       Done in {time.time()-t0:.1f}s  |  X: {X.shape}  y: {y.shape}")
    print_class_distribution(y, "Full dataset")

    # ── [2] Shuffle & split ───────────────────────────────────────────────────
    print("\n[2/6]  Splitting into train / val / test ...")
    perm   = np.random.permutation(len(y))
    X, y   = X[perm], y[perm]

    n       = len(y)
    n_train = int(0.70 * n)
    n_val   = int(0.15 * n)

    X_train, y_train = X[:n_train],            y[:n_train]
    X_val,   y_val   = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test,  y_test  = X[n_train+n_val:],      y[n_train+n_val:]

    print_class_distribution(y_train, "Train")
    print_class_distribution(y_val,   "Val  ")
    print_class_distribution(y_test,  "Test ")

    # ── [3] Normalize ─────────────────────────────────────────────────────────
    print("\n[3/6]  Fitting StandardScaler on training data ...")
    scaler    = fit_scaler(X_train)
    X_train_n = apply_scaler(X_train, scaler)
    X_val_n   = apply_scaler(X_val,   scaler)
    X_test_n  = apply_scaler(X_test,  scaler)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_scaler(scaler, SCALER_PATH)
    print(f"       Scaler saved -> {SCALER_PATH}")

    # ── [4] DataLoaders ───────────────────────────────────────────────────────
    train_loader = DataLoader(WristICUDataset(X_train_n, y_train),
                              batch_size=args.batch, shuffle=True,  num_workers=0, pin_memory=use_cuda)
    val_loader   = DataLoader(WristICUDataset(X_val_n,   y_val),
                              batch_size=args.batch, shuffle=False, num_workers=0, pin_memory=use_cuda)
    test_loader  = DataLoader(WristICUDataset(X_test_n,  y_test),
                              batch_size=args.batch, shuffle=False, num_workers=0, pin_memory=use_cuda)

    # ── [5] Model + optimizer ─────────────────────────────────────────────────
    print("\n[4/6]  Initialising model ...")
    model = WristICU_LSTM(
        hidden_size = args.hidden,
        num_layers  = args.layers,
        dropout     = args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"       Trainable parameters: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    criterion = nn.CrossEntropyLoss()   # balanced classes → equal weights

    # ── [6] Training loop ─────────────────────────────────────────────────────
    print(f"\n[5/6]  Training ...\n")
    print(f"  {'Epoch':>5}  {'TrainLoss':>10}  {'TrainAcc':>9}  "
          f"{'ValLoss':>8}  {'ValAcc':>8}  {'BestVal':>8}  {'LR':>9}")
    print("  " + "-" * 65)

    best_val_acc     = 0.0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        t_epoch = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        vl_loss, vl_acc = validate_epoch(model, val_loader, criterion, device)
        scheduler.step(vl_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        improved   = vl_acc > best_val_acc

        if improved:
            best_val_acc     = vl_acc
            patience_counter = 0
            # Persist best checkpoint
            torch.save(
                {
                    "epoch":       epoch,
                    "val_acc":     best_val_acc,
                    "model_state": model.state_dict(),
                    "config": {
                        "input_size":  N_FEATURES,
                        "hidden_size": args.hidden,
                        "num_layers":  args.layers,
                        "num_classes": N_CLASSES,
                        "dropout":     args.dropout,
                    },
                    "scaler_path": str(SCALER_PATH),
                    "class_names": CLASS_NAMES,
                    "feature_names": FEATURE_NAMES,
                },
                MODEL_PATH,
            )
        else:
            patience_counter += 1

        # Print every 5 epochs or on improvement
        if epoch % 5 == 0 or epoch == 1 or improved:
            flag = " *" if improved else "  "
            print(
                f"  {epoch:>5}  {tr_loss:>10.4f}  {tr_acc:>8.3f}  "
                f"{vl_loss:>8.4f}  {vl_acc:>8.3f}  "
                f"{best_val_acc:>8.3f}  {current_lr:>9.2e}{flag}"
            )

        if patience_counter >= args.patience:
            print(f"\n  Early stopping triggered at epoch {epoch}.")
            break

    # ── [7] Test evaluation ───────────────────────────────────────────────────
    print(f"\n[6/6]  Loading best checkpoint and evaluating on test set ...")
    ckpt = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    results = evaluate_test(model, test_loader, device)

    # ── Results ───────────────────────────────────────────────────────────────
    print("\n" + _bar())
    print("  TEST RESULTS")
    print(_bar())
    print(f"  Accuracy  : {results['accuracy']:.4f}  ({results['accuracy']*100:.1f}%)")
    print(f"  Precision : {results['precision']:.4f}  (weighted avg)")
    print(f"  Recall    : {results['recall']:.4f}  (weighted avg)")
    print(f"  F1-Score  : {results['f1']:.4f}  (weighted avg)")
    print()
    print("  Confusion Matrix  (rows = true, cols = predicted)")
    print_confusion_matrix(results["conf_matrix"])
    print()
    print("  Per-class Report")
    print(_bar("-"))
    for line in results["class_report"].splitlines():
        print(f"  {line}")
    print(_bar())
    print(f"  Best val accuracy : {best_val_acc:.4f}  (epoch {ckpt['epoch']})")
    print(f"  Model saved       : {MODEL_PATH}")
    print(f"  Scaler saved      : {SCALER_PATH}")
    print(_bar())
    print("  Research prototype only — not a medical diagnosis.")
    print(_bar())


# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()
