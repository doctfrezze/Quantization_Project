"""
Load and test MATR1 CNN student package exported by export_cnn.py.

This script loads the pre-trained model and runs inference on test data.
The SimpleMATR1CNN architecture is defined here (minimal inline definition needed to reconstruct the model).
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LEGACY_PKG_ROOT = PROJECT_ROOT / "exports" / "matr1_cnn_student_package"


def resolve_pkg_root() -> Path:
    """Support both current root layout and older exports-based layout."""
    root_pkg = PROJECT_ROOT
    if (root_pkg / "model" / "matr1_cnn_package.pkl").exists():
        return root_pkg
    return LEGACY_PKG_ROOT


class ConvModule(nn.Module):
    """Convolution module (needed to reconstruct SimpleMATR1CNN)."""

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
    """Simple CNN for MATR1 (needed to reconstruct the model)."""

    def __init__(self, in_channels: int = 1, channels: int = 16, input_height: int = 100, 
                 input_width: int = 1000, kernel_size: int = 3):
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


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    eps = 1e-8
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps))) * 100.0)


def main():
    """
    Load pre-trained SimpleMATR1CNN model from .pkl package and test on data.
    """
    pkg_root = resolve_pkg_root()
    pkl_path = pkg_root / "model" / "matr1_cnn_package.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(
            "Missing package. Checked: "
            f"{PROJECT_ROOT / 'model' / 'matr1_cnn_package.pkl'} and "
            f"{LEGACY_PKG_ROOT / 'model' / 'matr1_cnn_package.pkl'}"
        )

    print(f"Loading model package from: {pkl_path}")
    with open(pkl_path, "rb") as f:
        pkg = pickle.load(f)

    model_name = pkg.get("model_name", "UnknownModel")
    print(f"Model name: {model_name}")
    
    # Get metadata
    input_shape = pkg["input_shape"]
   # num_features = pkg["num_features"]
    
    print(f"Input shape: {input_shape}")

    # get the architecture parameters (if available)
    arch_params = pkg.get("arch_params", {})
    print(f"Model architecture parameters: {arch_params}\n")

    # layers info (if available)
    layers_info = pkg.get("layers_info", None)
    if layers_info is not None:
        print("Model layers:")
        for i, layer in enumerate(layers_info):
            print(f"  Layer {i+1}: {layer}")
        print()

    # Load test data
    X_test = np.load(pkg_root / "data" / "X_test.npy").astype(np.float32)
    y_test = np.load(pkg_root / "data" / "y_test.npy").astype(np.float32)

    print(f"Test data shape: X={X_test.shape}, y={y_test.shape}")

    # Get label transform parameters
    tfm = pkg["label_transform"]
    mean_log = float(tfm["mean_log"])
    std_log = float(tfm["std_log"])
    
    print(f"Label transform: mean_log={mean_log:.6f}, std_log={std_log:.6f}\n")

    # Reconstruct and load model
    print(f"Reconstructing {model_name} model...")
    model = SimpleMATR1CNN(in_channels=1, channels=16, input_height=100, input_width=1000)
    model.load_state_dict(pkg["state_dict"])
    print(f"✓ Model loaded successfully")
    
    model.eval()

    # Run inference
    print(f"\nRunning inference on test set (n={len(X_test)})...")
    with torch.no_grad():
        x = torch.from_numpy(X_test)
        if x.device.type != 'cpu':
            x = x.cpu()
        y_pred_z = model(x).detach().cpu().numpy().reshape(-1)

    # Inverse transform: z-score -> log-scale -> raw RUL
    y_pred_log = y_pred_z * std_log + mean_log
    y_pred_raw = np.exp(y_pred_log)

    # Compute metrics
    test_rmse = rmse(y_test, y_pred_raw)
    test_mae = mae(y_test, y_pred_raw)
    test_mape = mape(y_test, y_pred_raw)

    print(f"\n" + "="*60)
    print(f"TEST METRICS ({model_name})")
    print(f"="*60)
    print(f"RMSE: {test_rmse:.4f} cycles")
    print(f"MAE : {test_mae:.4f} cycles")
    print(f"MAPE: {test_mape:.4f}%")
    print(f"="*60)

    # Save predictions
    out = pd.DataFrame({
        "y_true": y_test,
        "y_pred": y_pred_raw,
        "abs_error": np.abs(y_test - y_pred_raw),
    })

    ids_path = pkg_root / "data" / "test_cell_ids.csv"
    if ids_path.exists():
        ids = pd.read_csv(ids_path)
        if "cell_id" in ids.columns and len(ids) == len(out):
            out.insert(0, "cell_id", ids["cell_id"].values)

    out_path = pkg_root / "model" / "test_predictions_from_pkl.csv"
    out.to_csv(out_path, index=False)
    print(f"\n✓ Predictions saved to: {out_path}")


if __name__ == "__main__":
    main()
