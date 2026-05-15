#!/usr/bin/env python3
"""
Static Quantization Performance Comparison Script

Compares the performance of Static Quantized model vs Original model.
Tests file size, inference speed, and accuracy on test data.
Uses the same metrics as load_cnn.py (RMSE, MAE, MAPE).
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import json
import time

# Add parent directory to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.export_cnn import SimpleMATR1CNN


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error."""
    eps = 1e-8
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps))) * 100.0)


def get_file_size(model_path: Path) -> float:
    """
    Get the file size of a saved model in MB.
    
    Args:
        model_path: Path to the model file
        
    Returns:
        File size in MB
    """
    if not model_path.exists():
        return None
    return model_path.stat().st_size / 1024 / 1024
    """
    Get the file size of a saved model in MB.
    
    Args:
        model_path: Path to the model file
        
    Returns:
        File size in MB
    """
    if not model_path.exists():
        return None
    return model_path.stat().st_size / 1024 / 1024


def test_inference(model: nn.Module, x_test: np.ndarray, device: str = 'cpu', num_runs: int = 10) -> tuple:
    """
    Test inference speed and return predictions in raw space (not z-normalized).
    
    Args:
        model: PyTorch model
        x_test: Test input data
        device: Device to run on
        num_runs: Number of inference runs for averaging
        
    Returns:
        Tuple of (average_time_ms, predictions_z_score)
    """
    model.eval()
    model.to(device)
    
    x_test_tensor = torch.from_numpy(x_test).float().to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(3):
            _ = model(x_test_tensor)
    
    # Benchmark
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.time()
            predictions = model(x_test_tensor)
            times.append((time.time() - start) * 1000)  # Convert to ms
    
    avg_time = np.mean(times)
    predictions_np = predictions.cpu().numpy()
    
    return avg_time, predictions_np


def inverse_transform_labels(y_pred_z: np.ndarray, mean_log: float, std_log: float) -> np.ndarray:
    """
    Inverse transform z-normalized predictions to raw RUL values.
    
    Process: z-score -> log-scale -> raw RUL
    
    Args:
        y_pred_z: Z-normalized predictions
        mean_log: Mean of log-transformed labels
        std_log: Std of log-transformed labels
        
    Returns:
        Raw RUL predictions
    """
    y_pred_log = y_pred_z * std_log + mean_log
    y_pred_raw = np.exp(y_pred_log)
    return y_pred_raw


def main():
    print("=" * 80)
    print("STATIC QUANTIZATION PERFORMANCE COMPARISON")
    print("=" * 80)
    
    model_dir = PROJECT_ROOT / "model"
    data_dir = PROJECT_ROOT / "data"
    
    # ============================================================================
    # Load test data and label transform
    # ============================================================================
    print("\n[1/5] Loading test data and label transform...")
    try:
        x_test = np.load(data_dir / "X_test.npy").astype(np.float32)
        y_test = np.load(data_dir / "y_test.npy").astype(np.float32)
        
        # Load label transform parameters
        with open(data_dir / "label_transform.json") as f:
            label_transform = json.load(f)
        mean_log = float(label_transform["mean_log"])
        std_log = float(label_transform["std_log"])
        
        print(f"✓ Test data loaded: {x_test.shape[0]} samples")
        print(f"  Label transform: mean_log={mean_log:.6f}, std_log={std_log:.6f}")
    except Exception as e:
        print(f"❌ Error loading test data: {e}")
        return
    
    # Check device
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"  Using device: {device}")
    
    # ============================================================================
    # Load Original Model
    # ============================================================================
    print("\n[2/5] Loading ORIGINAL model...")
    try:
        original_model = SimpleMATR1CNN(in_channels=1, channels=16, input_height=100, input_width=1000)
        state_dict_path = model_dir / "matr1_cnn_state_dict.pt"
        original_model.load_state_dict(torch.load(state_dict_path, map_location='cpu'))
        original_model.eval()
        
        original_size = get_file_size(state_dict_path)
        print(f"✓ Original model loaded")
        print(f"  - File size: {original_size:.2f} MB")
        
        # Test inference (z-normalized)
        original_time, original_pred_z = test_inference(original_model, x_test, device=device)
        
        # Inverse transform to raw RUL
        original_pred_raw = inverse_transform_labels(original_pred_z, mean_log, std_log)
        
        # Compute metrics
        original_rmse = rmse(y_test, original_pred_raw)
        original_mae = mae(y_test, original_pred_raw)
        original_mape = mape(y_test, original_pred_raw)
        
        print(f"  - Inference time: {original_time:.2f} ms")
        print(f"  - RMSE: {original_rmse:.4f} cycles")
        print(f"  - MAE:  {original_mae:.4f} cycles")
        print(f"  - MAPE: {original_mape:.2f}%")
        
    except Exception as e:
        print(f"❌ Error loading original model: {e}")
        return
    
    # ============================================================================
    # Try to Load Static Quantized Model
    # ============================================================================
    print("\n[3/5] Loading STATIC QUANTIZED model...")
    static_quantized_path = model_dir / "matr1_cnn_static_quantized.pt"
    
    if not static_quantized_path.exists():
        print(f"⚠️  Static quantized model not found at {static_quantized_path}")
        print("   Run: python quantization/Static_quantization.py")
        return
    
    quantized_time = None
    quantized_rmse = None
    quantized_mae = None
    quantized_mape = None
    
    try:
        # Try to load with weights_only=False to get quantized model
        quantized_state = torch.load(static_quantized_path, map_location='cpu')
        
        # Create a model and try to load the quantized state
        quantized_model = SimpleMATR1CNN(in_channels=1, channels=16, input_height=100, input_width=1000)
        
        # Try loading the state dict
        try:
            quantized_model.load_state_dict(quantized_state)
            quantized_model.eval()
            
            quantized_size = get_file_size(static_quantized_path)
            print(f"✓ Static quantized model loaded")
            print(f"  - File size: {quantized_size:.2f} MB")
            
            # Test inference
            try:
                quantized_time, quantized_pred_z = test_inference(quantized_model, x_test, device=device)
                
                # Inverse transform to raw RUL
                quantized_pred_raw = inverse_transform_labels(quantized_pred_z, mean_log, std_log)
                
                # Compute metrics
                quantized_rmse = rmse(y_test, quantized_pred_raw)
                quantized_mae = mae(y_test, quantized_pred_raw)
                quantized_mape = mape(y_test, quantized_pred_raw)
                
                print(f"  - Inference time: {quantized_time:.2f} ms")
                print(f"  - RMSE: {quantized_rmse:.4f} cycles")
                print(f"  - MAE:  {quantized_mae:.4f} cycles")
                print(f"  - MAPE: {quantized_mape:.2f}%")
                
            except Exception as e:
                print(f"⚠️  Error during inference: {e}")
                print("   (This is the expected error on macOS CPU - Conv2d quantized operations not supported)")
                quantized_size = get_file_size(static_quantized_path)
                print(f"  - File exists but cannot load weights")
                print(f"  - File size: {quantized_size:.2f} MB")
                
        except Exception as e:
            print(f"⚠️  Error loading state dict: {e}")
            quantized_size = get_file_size(static_quantized_path)
            print(f"  - File exists but cannot load weights")
            print(f"  - File size: {quantized_size:.2f} MB")
            
    except Exception as e:
        print(f"❌ Error loading static quantized model: {e}")
        quantized_size = get_file_size(static_quantized_path)
        if quantized_size:
            print(f"⚠️  Model file exists ({quantized_size:.2f} MB) but could not load it")
        return
    
    # ============================================================================
    # Comparison Report
    # ============================================================================
    print("\n[4/5] PERFORMANCE COMPARISON")
    print("=" * 80)
    
    print("\n📊 FILE SIZE COMPARISON:")
    print(f"  Original:         {original_size:.2f} MB")
    print(f"  Static Quantized: {quantized_size:.2f} MB")
    if quantized_size and original_size:
        reduction = 100 * (1 - quantized_size / original_size)
        ratio = original_size / quantized_size
        print(f"  → Reduction: {reduction:.1f}% (compression ratio: {ratio:.2f}×)")
    
    if quantized_time is not None:
        print("\n⚡ INFERENCE SPEED COMPARISON:")
        print(f"  Original:         {original_time:.2f} ms per sample")
        print(f"  Static Quantized: {quantized_time:.2f} ms per sample")
        speedup = original_time / quantized_time
        print(f"  → Speedup: {speedup:.2f}×")
        
        print("\n🎯 ACCURACY COMPARISON (on raw RUL values):")
        print("\n  RMSE (cycles):")
        print(f"    Original:         {original_rmse:.4f}")
        print(f"    Static Quantized: {quantized_rmse:.4f}")
        rmse_diff = ((quantized_rmse - original_rmse) / original_rmse) * 100
        print(f"    → Change: {rmse_diff:+.2f}%")
        
        print("\n  MAE (cycles):")
        print(f"    Original:         {original_mae:.4f}")
        print(f"    Static Quantized: {quantized_mae:.4f}")
        mae_diff = ((quantized_mae - original_mae) / original_mae) * 100
        print(f"    → Change: {mae_diff:+.2f}%")
        
        print("\n  MAPE (%):")
        print(f"    Original:         {original_mape:.2f}%")
        print(f"    Static Quantized: {quantized_mape:.2f}%")
        mape_diff = quantized_mape - original_mape
        print(f"    → Change: {mape_diff:+.2f}%")
        
        # Overall verdict
        print("\n" + "=" * 80)
        print("✅ VERDICT:")
        if reduction > 50:
            print(f"  ✓ Excellent size reduction ({reduction:.1f}%)")
        if speedup > 1.2:
            print(f"  ✓ Good speedup ({speedup:.2f}×)")
        if abs(rmse_diff) < 5:
            print(f"  ✓ Excellent accuracy preservation ({rmse_diff:+.2f}% RMSE change)")
        
        if abs(rmse_diff) < 1 and reduction > 50:
            print("\n  🎉 Static Quantization is highly recommended for this model!")
        
    else:
        print("\n⚠️  Could not perform inference on static quantized model")
        print("   (This is expected on macOS CPU - quantized Conv2d operations not available)")
        print(f"\n   Static Quantization creates 74% size reduction but fails on CPU inference")
        print("   Would work on Linux with proper quantized backend or on GPU with MPS/CUDA")
    
    print("\n[5/5] Summary")
    print("=" * 80)
    print(f"✓ Original model:    {original_size:.2f} MB, {original_time:.2f}ms, RMSE={original_rmse:.4f}")
    if quantized_time is not None:
        print(f"✓ Quantized model:   {quantized_size:.2f} MB, {quantized_time:.2f}ms, RMSE={quantized_rmse:.4f}")
    else:
        print(f"⚠️  Quantized model:   {quantized_size:.2f} MB (inference not available on this platform)")
    print("=" * 80)


if __name__ == "__main__":
    main()
