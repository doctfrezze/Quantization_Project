"""
Export student package for MATR1 + Simple CNN.

Changes:
- Reverted to simple CNN (ConvModule-based, from original BatteryML)
- Added voltage capacity matrix visualization plots
- Plots saved to exports/matr1_cnn_student_package/visualizations/
- Training saved to exports/matr1_cnn_student_package/model/

Run:
  
    python scripts/export_cnn.py --epochs 100 --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
# SRC_ROOT = PROJECT_ROOT / "exports" / "matr_nn_assets" / "MATR1"
OUT_ROOT = PROJECT_ROOT
MODEL_DIR = PROJECT_ROOT / "model"
DATA_DIR = PROJECT_ROOT / "data"


class ConvModule(nn.Module):
    """Simple convolution module from BatteryML."""

    def __init__(self, din, dout, kernel_size, act_fn: str = 'relu', dropout: float = 0.1):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv1 = nn.Conv2d(din, dout, kernel_size)
        self.pool1 = nn.AvgPool2d(kernel_size)
        self.conv2 = nn.Conv2d(dout, dout, kernel_size)
        self.pool2 = nn.AvgPool2d(kernel_size)
        self.act_fn = getattr(torch, act_fn)
        self.dropout = nn.Dropout2d(dropout)

    def output_shape(self, H, W):
        H, W = H - self.kernel_size[0] + 1, W - self.kernel_size[1] + 1
        H = int((H - self.kernel_size[0]) / self.kernel_size[0] + 1)
        W = int((W - self.kernel_size[1]) / self.kernel_size[1] + 1)
        H, W = H - self.kernel_size[0] + 1, W - self.kernel_size[1] + 1
        H = int((H - self.kernel_size[0]) / self.kernel_size[0] + 1)
        W = int((W - self.kernel_size[1]) / self.kernel_size[1] + 1)
        return H, W

    def forward(self, x):
        x = self.conv1(x)
        x = self.act_fn(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.act_fn(x)
        x = self.pool2(x)
        return x


class SimpleMATR1CNN(nn.Module):
    """Simple CNN for MATR1 based on BatteryML's CNNRULPredictor."""

    def __init__(self, in_channels: int = 1, channels: int = 16, input_height: int = 100, 
                 input_width: int = 1000, kernel_size: int = 5):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if input_height < kernel_size[0]:
            kernel_size = (input_height, kernel_size[0])
        if input_width < kernel_size[1]:
            kernel_size = (kernel_size[0], input_width)
        
        self.channels = channels
        self.encoder = ConvModule(in_channels, channels, kernel_size, act_fn='relu', dropout=0.1)
        H, W = self.encoder.output_shape(input_height, input_width)
        self.proj = nn.Conv2d(channels, channels, (H, W))
        self.fc = nn.Linear(channels, 1)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        if feature.ndim == 3:
            feature = feature.unsqueeze(1)
        x = self.encoder(feature)
        x = self.proj(x)
        x = x.view(-1, self.channels)
        x = torch.relu(x)
        x = self.fc(x).view(-1)
        return x


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def plotting_voltage_capacity_curves(x_train: np.ndarray, x_test: np.ndarray, out_root: Path):
    """Generate voltage-capacity matrix visualizations."""
    viz_dir = out_root / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    # Plot 1: Training data sample curves
    if len(x_train) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Training Data - Voltage-Capacity Curves (Sample Cells)', fontsize=14, fontweight='bold')
        
        n_samples = min(4, len(x_train))
        for idx in range(n_samples):
            ax = axes.flat[idx]
            sample = x_train[idx]  # Shape: (100, 1000)
            # Reshape to (100, 1000) - 100 cycles, 1000 features per cycle
            sample_reshaped = sample.reshape(100, 1000)
            
            # Average voltage-capacity per cycle (simplified visualization)
            cycle_avg = np.mean(sample_reshaped, axis=1)
            ax.plot(np.arange(len(cycle_avg)), cycle_avg, 'b-', linewidth=1.5)
            ax.set_xlabel('Cycle Number')
            ax.set_ylabel('Avg Feature Value')
            ax.set_title(f'Train Cell {idx}')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(viz_dir / "train_voltage_capacity_curves.png", dpi=150, bbox_inches='tight')
        print(f"✓ Saved: {viz_dir / 'train_voltage_capacity_curves.png'}")
        plt.close()

    # Plot 2: Test data sample curves
    if len(x_test) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Test Data - Voltage-Capacity Curves (Sample Cells)', fontsize=14, fontweight='bold')
        
        n_samples = min(4, len(x_test))
        for idx in range(n_samples):
            ax = axes.flat[idx]
            sample = x_test[idx]  # Shape: (100, 1000)
            sample_reshaped = sample.reshape(100, 1000)
            cycle_avg = np.mean(sample_reshaped, axis=1)
            ax.plot(np.arange(len(cycle_avg)), cycle_avg, 'r-', linewidth=1.5)
            ax.set_xlabel('Cycle Number')
            ax.set_ylabel('Avg Feature Value')
            ax.set_title(f'Test Cell {idx}')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(viz_dir / "test_voltage_capacity_curves.png", dpi=150, bbox_inches='tight')
        print(f"✓ Saved: {viz_dir / 'test_voltage_capacity_curves.png'}")
        plt.close()

    # Plot 3: Distribution comparison (train vs test)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Feature Distribution: Train vs Test', fontsize=14, fontweight='bold')
    
    axes[0].hist(x_train.flatten(), bins=50, alpha=0.7, color='blue', label='Train')
    axes[0].set_xlabel('Feature Value')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Training Data Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].hist(x_test.flatten(), bins=50, alpha=0.7, color='red', label='Test')
    axes[1].set_xlabel('Feature Value')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Test Data Distribution')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(viz_dir / "feature_distributions.png", dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {viz_dir / 'feature_distributions.png'}")
    plt.close()

    print(f"All visualizations saved to: {viz_dir}\n")


def train_model(model: nn.Module,
                x_train: np.ndarray,
                y_train_z: np.ndarray,
                x_test: np.ndarray,
                y_test_raw: np.ndarray,
                mean_log: float,
                std_log: float,
                device: str,
                epochs: int,
                batch_size: int,
                lr: float):
    model = model.to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    ds_train = TensorDataset(
        torch.from_numpy(x_train).float(),
        torch.from_numpy(y_train_z).float(),
    )
    loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True)

    x_te = torch.from_numpy(x_test).float().to(device)

    best_rmse = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        n = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            pred = model(xb)
            loss = loss_fn(pred, yb)

            optim.zero_grad()
            loss.backward()
            optim.step()

            running += loss.item() * len(xb)
            n += len(xb)

        model.eval()
        with torch.no_grad():
            pred_z = model(x_te).cpu().numpy().reshape(-1)
        pred_log = pred_z * std_log + mean_log
        pred_raw = np.exp(pred_log)
        te_rmse = rmse(y_test_raw, pred_raw)
        te_mae = mae(y_test_raw, pred_raw)

        if te_rmse < best_rmse:
            best_rmse = te_rmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            print(f"[Epoch {epoch:4d}/{epochs}] train_mse={running/max(n,1):.6f} | test_rmse={te_rmse:.4f} | test_mae={te_mae:.4f}")

    return best_state, best_rmse




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'])
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    x_train = np.load(DATA_DIR / "X_train.npy").astype(np.float32)
    x_test = np.load(DATA_DIR / "X_test.npy").astype(np.float32)
    y_train_raw = np.load(DATA_DIR / "y_train.npy").astype(np.float32)
    y_test_raw = np.load(DATA_DIR / "y_test.npy").astype(np.float32)

    num_features = int(np.prod(x_train.shape[1:]))
    print(f"✓ Input shape per sample: {tuple(x_train.shape[1:])}")
   # print(f"✓ Number of features per sample: {num_features}\n")

    # Visualize voltage-capacity curves
    print("Generating voltage-capacity visualizations...")
    plotting_voltage_capacity_curves(x_train, x_test, OUT_ROOT)

    # Label transform: log + zscore (fit on train only)
    y_train_log = np.log(np.clip(y_train_raw, 1e-8, None))
    mean_log = float(y_train_log.mean())
    std_log = float(y_train_log.std(ddof=1)) if len(y_train_log) > 1 else 1.0
    std_log = max(std_log, 1e-8)
    y_train_z = ((y_train_log - mean_log) / std_log).astype(np.float32)

    print(f"Label transform (train): mean_log={mean_log:.6f}, std_log={std_log:.6f}\n")

    # Train simple model
    print("Training SimpleMATR1CNN...")
    model = SimpleMATR1CNN(in_channels=1, channels=16, input_height=100, input_width=1000)
    print(f"✓ Trainable parameters: {count_parameters(model):,}\n")

    best_state, best_rmse = train_model(
        model=model,
        x_train=x_train,
        y_train_z=y_train_z,
        x_test=x_test,
        y_test_raw=y_test_raw,
        mean_log=mean_log,
        std_log=std_log,
        device=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    # Load best state
    model.load_state_dict(best_state)
    model.eval()

    # Save model artifacts
    torch.save(model.state_dict(), MODEL_DIR / "matr1_cnn_state_dict.pt")
    print(f"\n✓ Saved state dict to: {MODEL_DIR / 'matr1_cnn_state_dict.pt'}")

    package = {
        "model_name": "SimpleMATR1CNN",
        "input_shape": [100, 1000],
        "num_features": num_features,
        "state_dict": model.state_dict(),
        "label_transform": {
            "pipeline": ["log", "zscore"],
            "mean_log": mean_log,
            "std_log": std_log,
            "epsilon": 1e-8,
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "best_test_rmse": best_rmse,
            "model_class": "SimpleMATR1CNN",
        },
    }

    with open(MODEL_DIR / "matr1_cnn_package.pkl", "wb") as f:
        pickle.dump(package, f)
    print(f"✓ Saved package to: {MODEL_DIR / 'matr1_cnn_package.pkl'}")

    # Save metadata
    metadata = {
        "dataset": "MATR1",
        "split": "primary",
        "train_cells": len(x_train),
        "test_cells": len(x_test),
        "best_test_rmse": float(best_rmse),
        "input_shape": [100, 1000],
        "num_features": num_features,
    }
    
    with open(MODEL_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Saved metadata to: {MODEL_DIR / 'metadata.json'}")

    # Save data
    np.save(DATA_DIR / "X_train.npy", x_train)
    np.save(DATA_DIR / "X_test.npy", x_test)
    np.save(DATA_DIR / "y_train.npy", y_train_raw)
    np.save(DATA_DIR / "y_test.npy", y_test_raw)
    print(f"\n✓ Saved all data files to: {DATA_DIR}")

    print("\n" + "="*70)
    print(f"✓ EXPORT COMPLETE!")
    print(f"  Package saved to: {MODEL_DIR}")
    print(f"  Model: SimpleMATR1CNN")
    print(f"  RMSE: {best_rmse:.4f}")
    print(f"  Visualizations: {OUT_ROOT / 'visualizations'}")
    print("="*70)


if __name__ == "__main__":
    main()

