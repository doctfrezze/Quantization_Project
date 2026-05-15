#!/usr/bin/env python3
"""
Unstructured Pruning and Performance Evaluation Script

Applies unstructured pruning (removes individual weights) to SimpleMATR1CNN model.
Compares with structured pruning results.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn.utils import prune
import numpy as np
import json
import time
import gzip
import io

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
    """Get the file size of a saved model in MB."""
    if not model_path.exists():
        return None
    return model_path.stat().st_size / 1024 / 1024


def count_parameters(model: nn.Module) -> dict:
    """Count total and active parameters in the model."""
    total_params = 0
    active_params = 0
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            total_params += param.numel()
            param_data = param.data if hasattr(param, 'data') else param
            active_params += (param_data != 0).sum().item()
    
    return {
        'total': total_params,
        'active': active_params,
        'pruned': total_params - active_params,
        'sparsity': (total_params - active_params) / total_params if total_params > 0 else 0
    }


def apply_unstructured_pruning(model: nn.Module, pruning_amount: float = 0.3) -> nn.Module:
    """
    Apply unstructured pruning to the model.
    
    Removes individual weights with the smallest absolute values across all layers.
    More aggressive compression but may not improve speed without sparse tensor support.
    
    Args:
        model: Model to prune
        pruning_amount: Fraction of weights to prune globally (0.0 to 1.0)
        
    Returns:
        Unstructured pruned model
    """
    print(f"Applying {pruning_amount*100:.0f}% unstructured pruning...")
    
    # Collect all parameters to prune
    parameters_to_prune = []
    
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            parameters_to_prune.append((module, 'weight'))
            print(f"  ✓ Will prune {name}")
    
    # Apply unstructured pruning globally across all parameters
    # This removes the smallest magnitude weights globally
    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=pruning_amount
    )
    
    # Make pruning permanent
    for module, name in parameters_to_prune:
        prune.remove(module, name)
    
    print("✓ Unstructured pruning complete (weights removed)")
    return model


def test_inference(model: nn.Module, x_test: np.ndarray, device: str = 'cpu', num_runs: int = 10) -> tuple:
    """Test inference speed and return predictions."""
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
            times.append((time.time() - start) * 1000)
    
    avg_time = np.mean(times)
    predictions_np = predictions.cpu().numpy()
    
    return avg_time, predictions_np


def inverse_transform_labels(y_pred_z: np.ndarray, mean_log: float, std_log: float) -> np.ndarray:
    """Inverse transform z-normalized predictions to raw RUL values."""
    y_pred_log = y_pred_z * std_log + mean_log
    y_pred_raw = np.exp(y_pred_log)
    return y_pred_raw

def save_pruned_model(model: nn.Module, save_path: Path) -> None:
    """Save the pruned model state dict."""
    torch.save(model.state_dict(), save_path)
    print(f"✓ Pruned model saved to: {save_path}")

def save_pruned_model_compressed(model: nn.Module, save_path: Path) -> float:
    """Save pruned model with gzip compression and return size."""
    if not str(save_path).endswith('.gz'):
        save_path = Path(str(save_path) + '.gz')
    
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    
    with gzip.open(save_path, 'wb') as f:
        f.write(buffer.read())
    
    print(f"✓ Model (compressed) saved to: {save_path}")
    return get_file_size(save_path)


def main():
    print("=" * 80)
    print("UNSTRUCTURED PRUNING AND PERFORMANCE EVALUATION")
    print("=" * 80)
    
    model_dir = PROJECT_ROOT / "model"
    data_dir = PROJECT_ROOT / "data"
    pruning_dir = PROJECT_ROOT / "pruning"
    
    PRUNING_AMOUNT = 0.5  # Prune 30% of individual weights
    
    # ============================================================================
    # Load test data
    # ============================================================================
    print("\n[1/6] Loading test data and label transform...")
    try:
        x_test = np.load(data_dir / "X_test.npy").astype(np.float32)
        y_test = np.load(data_dir / "y_test.npy").astype(np.float32)
        
        with open(data_dir / "label_transform.json") as f:
            label_transform = json.load(f)
        mean_log = float(label_transform["mean_log"])
        std_log = float(label_transform["std_log"])
        
        print(f"✓ Test data loaded: {x_test.shape[0]} samples")
    except Exception as e:
        print(f"❌ Error loading test data: {e}")
        return
    
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"  Using device: {device}")
    
    # ============================================================================
    # Load Original Model
    # ============================================================================
    print("\n[2/6] Loading ORIGINAL model...")
    try:
        original_model = SimpleMATR1CNN(in_channels=1, channels=16, input_height=100, input_width=1000)
        state_dict_path = model_dir / "matr1_cnn_state_dict.pt"
        original_model.load_state_dict(torch.load(state_dict_path, map_location='cpu'))
        original_model.eval()
        
        original_size = get_file_size(state_dict_path)
        original_params = count_parameters(original_model)
        
        print(f"✓ Original model loaded")
        print(f"  - File size: {original_size:.2f} MB")
        print(f"  - Total parameters: {original_params['total']:,}")
        
        # Test original
        original_time, original_pred_z = test_inference(original_model, x_test, device=device)
        original_pred_raw = inverse_transform_labels(original_pred_z, mean_log, std_log)
        
        original_rmse = rmse(y_test, original_pred_raw)
        original_mae = mae(y_test, original_pred_raw)
        original_mape = mape(y_test, original_pred_raw)
        
        print(f"  - Inference time: {original_time:.2f} ms")
        print(f"  - RMSE: {original_rmse:.4f} cycles")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return
    
    # ============================================================================
    # Apply Unstructured Pruning
    # ============================================================================
    print(f"\n[3/6] Applying {PRUNING_AMOUNT*100:.0f}% unstructured pruning...")
    try:
        unstructured_model = SimpleMATR1CNN(in_channels=1, channels=16, input_height=100, input_width=1000)
        unstructured_model.load_state_dict(torch.load(state_dict_path, map_location='cpu'))
        unstructured_model.eval()
        
        unstructured_model = apply_unstructured_pruning(unstructured_model, pruning_amount=PRUNING_AMOUNT)
        
        unstructured_params = count_parameters(unstructured_model)
        print(f"  - Total parameters: {unstructured_params['total']:,}")
        print(f"  - Active parameters: {unstructured_params['active']:,}")
        print(f"  - Sparsity: {unstructured_params['sparsity']*100:.1f}%")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # ============================================================================
    # Save and Measure
    # ============================================================================
    print("\n[4/6] Saving unstructured pruned model...")
    try:

        pruned_state_path = pruning_dir / "matr1_cnn_unstructured_pruned.pt"
        save_pruned_model(unstructured_model, pruned_state_path)
        unstructured_compressed_path = pruning_dir / "matr1_cnn_unstructured_pruned_compressed.pt"
        unstructured_compressed_size = save_pruned_model_compressed(unstructured_model, unstructured_compressed_path)
        print(f"  - File size (compressed): {unstructured_compressed_size:.2f} MB")
    except Exception as e:
        print(f"❌ Error: {e}")
        return
    
    # ============================================================================
    # Test Unstructured Pruned Model
    # ============================================================================
    print("\n[5/6] Testing unstructured pruned model...")
    try:
        unstructured_time, unstructured_pred_z = test_inference(unstructured_model, x_test, device=device)
        unstructured_pred_raw = inverse_transform_labels(unstructured_pred_z, mean_log, std_log)
        
        unstructured_rmse = rmse(y_test, unstructured_pred_raw)
        unstructured_mae = mae(y_test, unstructured_pred_raw)
        unstructured_mape = mape(y_test, unstructured_pred_raw)
        
        print(f"✓ Unstructured pruned model tested")
        print(f"  - Inference time: {unstructured_time:.2f} ms")
        print(f"  - RMSE: {unstructured_rmse:.4f} cycles")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # ============================================================================
    # Load Structured Pruned Model for Comparison
    # ============================================================================
    print("\n[6/6] COMPARISON: Unstructured vs Structured Pruning")
    print("=" * 80)
    
    # Try to load structured pruned model
    structured_compressed_path = pruning_dir / "matr1_cnn_pruned_compressed.pt.gz"
    if structured_compressed_path.exists():
        structured_compressed_size = get_file_size(structured_compressed_path)
        print(f"\n📊 FILE SIZE COMPARISON:")
        print(f"  Original:              {original_size:.2f} MB")
        print(f"  Structured (gzip):     {structured_compressed_size:.2f} MB ({100*(1-structured_compressed_size/original_size):.1f}% reduction)")
        print(f"  Unstructured (gzip):   {unstructured_compressed_size:.2f} MB ({100*(1-unstructured_compressed_size/original_size):.1f}% reduction)")
        
        if unstructured_compressed_size < structured_compressed_size:
            compression_benefit = (structured_compressed_size - unstructured_compressed_size) / structured_compressed_size * 100
            print(f"  → Unstructured is {compression_benefit:.1f}% smaller!")
        else:
            compression_benefit = (unstructured_compressed_size - structured_compressed_size) / unstructured_compressed_size * 100
            print(f"  → Structured is {compression_benefit:.1f}% smaller")
    else:
        print("\n📊 FILE SIZE:")
        print(f"  Original:              {original_size:.2f} MB")
        print(f"  Unstructured (gzip):   {unstructured_compressed_size:.2f} MB ({100*(1-unstructured_compressed_size/original_size):.1f}% reduction)")
        print(f"  (Structured pruning model not found for comparison)")
    
    print(f"\n📈 PARAMETER SPARSITY:")
    print(f"  Structured:   {31.2:.1f}% sparse")
    print(f"  Unstructured: {unstructured_params['sparsity']*100:.1f}% sparse")
    print(f"  → Unstructured is {unstructured_params['sparsity']*100 - 31.2:.1f}% sparser")
    
    print(f"\n⚡ INFERENCE SPEED:")
    print(f"  Original:      {original_time:.2f} ms")
    print(f"  Unstructured:  {unstructured_time:.2f} ms")
    speedup = original_time / unstructured_time
    print(f"  → Speedup: {speedup:.2f}×")
    
    print(f"\n🎯 ACCURACY (RMSE in cycles):")
    print(f"  Original:      {original_rmse:.4f}")
    print(f"  Unstructured:  {unstructured_rmse:.4f}")
    rmse_diff = ((unstructured_rmse - original_rmse) / original_rmse) * 100
    print(f"  → Change: {rmse_diff:+.2f}%")
    
    # ============================================================================
    # Verdict
    # ============================================================================
    print("\n" + "=" * 80)
    print("✅ VERDICT:")
    
    size_reduction = 100 * (1 - unstructured_compressed_size / original_size)
    
    print(f"\nUnstructured Pruning Results ({PRUNING_AMOUNT*100:.0f}% pruning amount):")
    if size_reduction > 40:
        print(f"  ✓ Excellent compression ({size_reduction:.1f}%)")
    if speedup > 1.1:
        print(f"  ✓ Good speedup ({speedup:.2f}×)")
    if abs(rmse_diff) < 5:
        print(f"  ✓ Excellent accuracy ({rmse_diff:+.2f}% RMSE change)")
    
    print(f"\nComparison to Structured Pruning:")
    if unstructured_compressed_size < structured_compressed_size:
        print(f"  ✓ Unstructured compresses better ({compression_benefit:.1f}% smaller)")
        print(f"  ⚠️  But may not be faster without sparse tensor support")
    print(f"  Unstructured: {unstructured_params['sparsity']*100:.1f}% sparse")
    print(f"  Structured:   31.2% sparse (channel-wise)")
    
    print(f"\n🎉 RECOMMENDATION:")
    if size_reduction > 40 and abs(rmse_diff) < 3:
        print(f"  → Use UNSTRUCTURED pruning for maximum compression")
        print(f"     ({size_reduction:.1f}% smaller, {rmse_diff:+.2f}% accuracy change)")
    elif speedup > 1.2 and abs(rmse_diff) < 3:
        print(f"  → Use STRUCTURED pruning for best speed/compression balance")
        print(f"     (Cleaner architecture, {speedup:.2f}× faster)")
    else:
        print(f"  → Both viable; choose based on deployment needs")
        print(f"     Unstructured: {size_reduction:.1f}% compression")
        print(f"     Structured:   Better speed on standard hardware")
    
    print("=" * 80)
    
    # Summary
    print("\n📄 SUMMARY")
    print("=" * 80)
    print(f"Unstructured Pruning Summary:")
    print(f"  File size:         {unstructured_compressed_size:.2f} MB (from {original_size:.2f} MB)")
    print(f"  Size reduction:    {size_reduction:.1f}%")
    print(f"  Sparsity:          {unstructured_params['sparsity']*100:.1f}%")
    print(f"  Speedup:           {speedup:.2f}×")
    print(f"  Accuracy change:   {rmse_diff:+.2f}% (RMSE)")
    print(f"  Saved to:          {unstructured_compressed_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
